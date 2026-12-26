// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs (one a card), a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace basalt::models::museglimmer {

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        for (int b = 0; b < 2; ++b)
            for (cudaEvent_t e : {c.sent[b], c.taken[b], c.through[b]})
                if (e) cudaEventDestroy(e);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    if (taps) cudaFree(taps);
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        bool ok = true;
        for (int b = 0; b < 2; ++b)
            for (cudaEvent_t* e : {&cd.sent[b], &cd.taken[b], &cd.through[b]}) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: the flags, then each later card's input (x fp32, act bf16), then the rows back
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2, flags = 256;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t bytes = flags + (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    uint32_t* flag = reinterpret_cast<uint32_t*>(at);
    at += flags;
    into.assign((size_t) n, Hand{});
    for (int c = 1; c < n; ++c) {
        Hand& h = into[(size_t) c];
        h.flag = flag + 16 * c;   // each flag on its own 64 bytes
        h.x = reinterpret_cast<float*>(at);
        h.act = reinterpret_cast<float*>(at + x);
        at += x + act;
    }
    ret_flag = flag;
    ret = reinterpret_cast<float*>(at);
    at += x;
    tap.assign(kTaps, nullptr);
    for (int j = 0; j < kTaps; ++j)
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            tap[(size_t) j] = reinterpret_cast<float*>(at);
            at += x;
        }
    return true;
}

namespace {
// A chunk's rows between two cards: the residual fp32, then the next layer's input, normed (STQ) or packed with its token scales.
constexpr size_t kRowsAlign = 4096;
size_t chunk_residual_bytes(const Geometry& g) { return ((size_t) kChunk * g.n_embd * 4 + kRowsAlign - 1) / kRowsAlign * kRowsAlign; }
size_t chunk_rows_bytes(const Geometry& g) {
    return chunk_residual_bytes(g) + std::max((size_t) kChunk * g.n_embd * 4, PromptPath::act_rows_bytes(kChunk, g.n_embd) + kRowsAlign + (size_t) kChunk * 4);
}
}  // namespace

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    // the prompt chunks' way from card to card, and the drafter's taps from the later cards: two chunks' each
    const auto host = [&](size_t bytes, void** p) {
        if (cudaHostAlloc(p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "out of page-locked memory for the split's prompt rows";
            return false;
        }
        sp->host.push_back(*p);
        return true;
    };
    for (size_t c = 1; c < sp->cards.size(); ++c)
        for (uint8_t*& p : sp->cards[c].rows)
            if (!host(chunk_rows_bytes(g_), (void**) &p)) return false;
    if (m_.has_drafter()) {
        int first = 0;
        while (first < kTaps && m_.card_of(kTapLayers[first]) == 0) ++first;
        if (first < kTaps && !host(PromptPath::tap_rows_bytes(g_, first), &sp->tap_rows)) return false;
        if (cudaMalloc(&sp->taps, PromptPath::tap_sum_bytes(g_)) != cudaSuccess) {
            cudaGetLastError();
            err = "out of memory for the split's tap sums";
            return false;
        }
        sh_->prompt.tap_sets(sp->taps, sp->tap_rows, first);
    }
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// ---- a window: one graph a card

// The main card: the embedding, its layers, the rows to the next card; then the last card's final-normed rows back and the
// head over the last `head` rows (as body()).
void Session::split_main_body(int rows, int head, int64_t full_keys, float* logits) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        const Mat& em = m_.embedding();
        embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, full_keys, stream_);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
    bk::signal_flag(h.flag, 1, stream_);
    bk::wait_flag_ge(sp.ret_flag, 1, stream_);
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps, in j order after the main card's
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(x.mlp, sp.tap[(size_t) j], n, stream_);
            drafter_tap(j, x.mlp, rows);
        }
    if (head <= 0) return;
    bk::copy_from_mapped(x.xn + (size_t) (rows - head) * E, sp.ret + (size_t) (rows - head) * E, (int64_t) head * E, stream_);
    bk::PdlScope pdl(true, true);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, int64_t full_keys) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::wait_flag_ge(in.flag, 1, st);
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, full_keys, st);
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
        bk::signal_flag(out.flag, 1, st);
    } else {
        bk::copy_from_mapped(sp.ret, x.xn, n, st);
        bk::signal_flag(sp.ret_flag, 1, st);
    }
}

// A window over the cards: every card's graph for the window's shape (a decode window's `shape`, or a batch's composition
// from view_), captured before any of them runs (a graph waits on the card before it, so no kernel may load lazily while a
// wait holds a card), the later cards' launched first. The window before has run on every card when the flags come down.
bool Session::split_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err) {
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) *(volatile uint32_t*) sp.into[(size_t) c].flag = 0;
    *(volatile uint32_t*) sp.ret_flag = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
    }
    std::vector<core::CapturedGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<core::CapturedGraph> fresh((size_t) n);
        for (int c = n - 1; c >= 0; --c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            if (!fresh[(size_t) c].begin(st, err)) return false;
            if (c > 0) split_card_body(c, rows, full_keys);
            else split_main_body(rows, head, full_keys, logits);
            if (!fresh[(size_t) c].end(st, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    for (int c = n - 1; c > 0; --c) {
        const core::OnDevice on(m_.device_of(c));
        if (!(*gs)[(size_t) c].launch(sp.cards[(size_t) c].stream, err)) return false;
    }
    return (*gs)[0].launch(stream_, err);
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut). The call returns with the cards still at work, and a card is free for the
// next chunk once its rows are out: split_finish or split_flush ends the chunk.
void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd, set = sp.tail.set ^ 1;
    sh_->prompt.use_taps(set);
    if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0));
    else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        PromptPath& p = cd.sh->prompt;
        struct Part {
            const void* from;
            void* to;
            size_t at, bytes;
        } parts[3];
        int k = 0;
        const size_t x = chunk_residual_bytes(g_), act = PromptPath::act_rows_bytes(n, E);
        parts[k++] = {prev->x_rows(), p.x_rows(), 0, (size_t) n * E * 4};
        if (m_.layer(m_.cut().begin(c)).stq_qgkv.blob) {
            parts[k++] = {prev->xn_rows(), p.xn_rows(), x, (size_t) n * E * 4};
        } else {
            parts[k++] = {prev->a4_rows(), p.a4_rows(), x, act};
            parts[k++] = {prev->gs_rows(), p.gs_rows(), x + (act + kRowsAlign - 1) / kRowsAlign * kRowsAlign, (size_t) n * 4};
        }
        {
            const core::OnDevice on(before.dev);
            cudaStreamWaitEvent(prev_st, cd.taken[set], 0);   // the rows of the chunk before the last
            for (int i = 0; i < k; ++i) cudaMemcpyAsync(cd.rows[set] + parts[i].at, parts[i].from, parts[i].bytes, cudaMemcpyDeviceToHost, prev_st);
            cudaEventRecord(before.sent[set], prev_st);
        }
        const core::OnDevice on(cd.dev);
        p.taps_to(&sh_->prompt, set);
        cudaStreamWaitEvent(cd.stream, before.sent[set], 0);
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        for (int i = 0; i < k; ++i) cudaMemcpyAsync(parts[i].to, cd.rows[set] + parts[i].at, parts[i].bytes, cudaMemcpyHostToDevice, cd.stream);
        cudaEventRecord(cd.taken[set], cd.stream);
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false);
        cudaEventRecord(cd.through[set], cd.stream);
        prev = &p;
        prev_st = cd.stream;
    }
    const SplitShared::Tail last = sp.tail;
    sp.tail = {n, set, pos0, tokens != nullptr};
    split_finish(last);   // the chunk before this one
}

// A chunk's end on the main card, once the later cards are through it: their taps and the drafter's commit.
void Session::split_finish(const SplitShared::Tail& t) {
    if (t.rows <= 0) return;
    SplitShared& sp = *sh_->split;
    for (size_t c = 1; c < sp.cards.size(); ++c) cudaStreamWaitEvent(stream_, sp.cards[c].through[t.set], 0);
    if (!ds_ || !t.commit) return;
    sh_->prompt.late_taps(t.set, t.rows, stream_);
    sh_->prompt.draft_commit(*ds_, t.rows, t.pos0, stream_);
}

// The main card's stream past every chunk; false when a card's work failed.
bool Session::split_flush() {
    SplitShared& sp = *sh_->split;
    const SplitShared::Tail last = sp.tail;
    sp.tail.rows = 0;
    split_finish(last);
    return sp.sync();
}

}  // namespace basalt::models::museglimmer
