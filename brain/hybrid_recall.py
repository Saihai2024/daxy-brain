"""混合召回:换个说法问也能找到已存的知识。

主路径(SDR key + topic bigram 门控)只认「问题和 topic 字面重叠」。用户换个说法
(「光的速度有多快」vs topic「光速是多少」)就落空。这里补两条通道,只在主路径
答不上时才启用(兜底,不改变主路径已经答对的题):

1. 内容 BM25(默认开,零依赖):检索面 = topic + 内容前 300 字,字符 bigram。
   「世界最高峰海拔多少米」和内容「珠穆朗玛峰海拔约 8848.86 米」共享「海拔」。
   打分用 rel = BM25 / 该 query 的理论满分(和 thinking_index 同一套口径),
   rel 读作「这个问题有多大比例被这条记忆解释掉了」。
2. 向量语义(可选):设了 BRAIN_EMBED_MODEL(sentence-transformers 模型名或本地
   目录,推荐 BAAI/bge-small-zh-v1.5,MIT 协议,CPU 可跑)才启用。没装/下载失败
   一律静默降级到只用 BM25,绝不拖垮主服务。

阈值在 benchmarks/memory_dev_suite.json(调参集)上定,评测集 memory_eval_suite.json
不参与调参。
"""
import math
import os
import threading

import numpy as np

K1 = 1.5
B = 0.75
CONTENT_CHARS = 300
# 在调参集(memory_dev_suite.json)上定的阈值,两种规模都看了:
#   只有 30 条知识时:rel≥0.30 且 ≥2 个 bigram 命中 → 换说法 +4/14,错配 0,库外误答 0/15
#   加 2052 条百科干扰后:同阈值 → 换说法 +8/14,错配 1,库外误答 0/15
#   阈值再低(0.12~0.25)在干扰规模下库外问题开始被误答(1~2/15),所以取 0.30。
# rel 会随库的规模变化(IDF),换到自己的语料上建议用调参集重标定;环境变量可覆盖。
MIN_REL = float(os.environ.get("BRAIN_HYBRID_MIN_REL", "0.30"))
MIN_COS = float(os.environ.get("BRAIN_HYBRID_MIN_COS", "0.80"))
# 向量与 BM25 都给了候选时,向量分达到这个值即可放行(rel 只需过 MIN_REL 的一半)
JOINT_COS = float(os.environ.get("BRAIN_HYBRID_JOINT_COS", "0.65"))
# 至少要有这么多个不同的实义 bigram 对上,防止只靠一个碰巧重合的词放行
MIN_MATCHED = int(os.environ.get("BRAIN_HYBRID_MIN_MATCHED", "2"))
TOP_K = 20


def _bigrams(text, strip):
    """实义字符 bigram:剔除「什么/为什」这类疑问虚词 bigram(和主路径同一张表)。"""
    from brain.cognitive_brain import _STOP_BIGRAMS
    t = strip(text or "")
    if len(t) < 2:
        return [t] if t and t not in _STOP_BIGRAMS else []
    return [g for g in (t[i:i + 2] for i in range(len(t) - 1)) if g not in _STOP_BIGRAMS]


class _Embedder:
    """sentence-transformers 的薄封装。任何失败都把自己标成不可用。"""

    def __init__(self, name):
        self.name = name
        self.ok = False
        self._model = None
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(name, device="cpu")
            self.ok = True
        except Exception as e:  # 没装 / 下载不了 / 模型坏了
            print(f"[hybrid] 向量模型不可用,只用 BM25: {e}")

    def encode(self, texts):
        v = self._model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                               show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


class HybridRecall:
    """挂在 CognitiveBrain 上的增量索引。memory 只追加,所以按下标增量建。"""

    def __init__(self, brain, embedder=None):
        self.brain = brain
        self._lock = threading.RLock()
        self._filled = 0
        self._docs = []      # 每条记忆的 {bigram: tf}
        self._lens = []
        self._df = {}
        self._post = {}      # bigram -> [下标]
        self._emb = None     # [n, d] 归一化向量(topic + 内容开头)
        self._emb_filled = 0
        if embedder is None:
            name = os.environ.get("BRAIN_EMBED_MODEL", "").strip()
            embedder = _Embedder(name) if name else None
        self.embedder = embedder if (embedder is not None and getattr(embedder, "ok", True)) else None

    # ---------------- 索引 ----------------
    def _surface(self, m):
        return (m.get("topic") or "") + " " + (m.get("content") or "")[:CONTENT_CHARS]

    def _sync(self):
        from brain.cognitive_brain import _GATE_STRIP_RE
        strip = lambda s: _GATE_STRIP_RE.sub("", s).lower()
        mem = self.brain.memory
        n = len(mem)
        if self._filled > n:                         # 整脑被替换:重建
            self.__init__(self.brain, self.embedder)
        for i in range(self._filled, n):
            tf = {}
            for g in _bigrams(self._surface(mem[i]), strip):
                tf[g] = tf.get(g, 0) + 1
            self._docs.append(tf)
            self._lens.append(sum(tf.values()) or 1)
            for g in tf:
                self._df[g] = self._df.get(g, 0) + 1
                self._post.setdefault(g, []).append(i)
        self._filled = n
        if self.embedder is not None and self._emb_filled < n:
            new = self.embedder.encode([self._surface(m) for m in mem[self._emb_filled:n]])
            self._emb = new if self._emb is None else np.vstack([self._emb, new])
            self._emb_filled = n
        return strip

    # ---------------- 检索 ----------------
    def _bm25(self, query, strip):
        from brain.cognitive_brain import _strip_question_template
        core = _strip_question_template(query) or query
        qtf = {}
        for g in _bigrams(core, strip):
            qtf[g] = qtf.get(g, 0) + 1
        if not qtf:
            return {}, {}
        n = max(1, self._filled)
        avg = sum(self._lens) / n if self._lens else 1.0
        idf = lambda g: math.log(1 + (n - self._df.get(g, 0) + 0.5) / (self._df.get(g, 0) + 0.5))
        ceiling = sum(idf(g) * q * (K1 + 1) / K1 for g, q in qtf.items()) or 1.0
        scores, matched = {}, {}
        for g, q in qtf.items():
            w = idf(g)
            for i in self._post.get(g, ()):
                f = self._docs[i][g]
                dl = self._lens[i]
                scores[i] = scores.get(i, 0.0) + w * q * f * (K1 + 1) / (
                    f + K1 * (1 - B + B * dl / avg))
                matched[i] = matched.get(i, 0) + 1
        return {i: s / ceiling for i, s in scores.items()}, matched

    def search(self, query, top_k=5):
        """返回 [(下标, rel, cos, 命中的不同 bigram 数)],只含仍生效的左脑知识,
        按融合分降序。cos 无向量时为 None。"""
        from brain.cognitive_brain import _eff_cred
        with self._lock:
            strip = self._sync()
            rel, matched = self._bm25(query, strip)
            cos = {}
            if self.embedder is not None and self._emb is not None and len(self._emb):
                q = self.embedder.encode([query])[0]
                sims = self._emb @ q
                for i in np.argsort(-sims)[:TOP_K]:
                    cos[int(i)] = float(sims[i])
            cand = set(sorted(rel, key=lambda i: -rel[i])[:TOP_K]) | set(cos)
            out = []
            for i in cand:
                m = self.brain.memory[i]
                if _eff_cred(m) < 0 or m.get("hemisphere", "left") == "right":
                    continue
                r, c = rel.get(i, 0.0), cos.get(i)
                fused = r + (c if c is not None else 0.0)
                out.append((fused, i, r, c, matched.get(i, 0)))
            out.sort(key=lambda x: -x[0])
            return [(i, r, c, k) for _, i, r, c, k in out[:top_k]]

    def best(self, query):
        """过阈值的最佳候选 (下标, rel, cos),否则 None。"""
        for i, r, c, k in self.search(query, top_k=3):
            if r >= MIN_REL and k >= MIN_MATCHED:
                return i, r, c
            if c is not None and (c >= MIN_COS or (c >= JOINT_COS and r >= MIN_REL / 2)):
                return i, r, c
            return None          # 只看第一名:第一名都不够就拒答,不往下捞
        return None
