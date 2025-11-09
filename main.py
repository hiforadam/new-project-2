#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pattern Trigger AI — v5.2 (PUL + PSR + Meaning-Space)
- Keeps all prior functionality (v5.1).
- NEW (Train): Meaning-Space guided learning — before persisting patterns, learn the
  context/meaning space for each sensor and re-weight token/bigram stats accordingly.
- NEW (Infer): Adaptive PSR — auto-adjusts outlier threshold & adoption probability
  based on certainty (dyn+gates concentration) and target-length progress.
- No lexical hardcoding (no fixed word lists). All decisions come from stats/structure.
"""
from __future__ import annotations
import argparse, json, os, re, random, math
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

# ---------------- Utilities ----------------
def extract_ngrams(tokens, n=2):
    if not tokens: return []
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

def tok(text: str):
    return [w for w in re.sub(r"[^\w\-/%\.\(\):;]", " ", str(text)).split() if w]

def tokenize_for_similarity(x):
    if isinstance(x, str): return tok(x)
    if isinstance(x, (list, tuple)): return list(x)
    if isinstance(x, Counter):
        out=[]; 
        for k,v in x.items(): out.extend([k]*min(int(v),5))
        return out
    return tok(str(x))

def cosine_counts(a, b):
    if not a or not b: return 0.0
    A = tokenize_for_similarity(a); B = tokenize_for_similarity(b)
    if not A or not B: return 0.0
    ca, cb = Counter(A), Counter(B)
    dot = sum(ca[t]*cb[t] for t in ca if t in cb)
    na = math.sqrt(sum(v*v for v in ca.values())); nb = math.sqrt(sum(v*v for v in cb.values()))
    if na==0 or nb==0: return 0.0
    base = dot/(na*nb)
    bigA, bigB = set(extract_ngrams(A,2)), set(extract_ngrams(B,2))
    triA, triB = set(extract_ngrams(A,3)), set(extract_ngrams(B,3))
    bo = len(bigA & bigB)/max(1, len(bigA | bigB))
    to = len(triA & triB)/max(1, len(triA | triB))
    return 0.6*base + 0.3*bo + 0.1*to

def read_jsonl(path: str):
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            rows.append(json.loads(line))
    return rows

def clean_text(text: str) -> str:
    if not text or not isinstance(text, str): return ""
    text = re.sub(r'http[s]?://\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[!?]{4,}', '...', text)
    text = re.sub(r'\.{4,}', '...', text)
    text = re.sub(r'\s+', ' ', text)
    words = re.sub(r"[^\w\-/%\.\(\):;]", " ", text).split()
    if len(words) < 3: return ""
    if len(words) > 500: return ""
    if len(words) > 10:
        unique_ratio = len(set(words))/len(words)
        if unique_ratio < 0.3: return ""
    return text.strip()

def validate_data_quality(rows):
    original_count=len(rows); cleaned_rows=[]; stats={"original":original_count,"cleaned":0,
        "removed_empty":0,"removed_short":0,"removed_long":0,"removed_repetitive":0}
    for row in rows:
        text = row.get("text","")
        if not text: stats["removed_empty"]+=1; continue
        ct = clean_text(text)
        if not ct:
            words = re.sub(r"[^\w\-/%\.\(\):;]", " ", text).split()
            if len(words)<3: stats["removed_short"]+=1
            elif len(words)>500: stats["removed_long"]+=1
            else: stats["removed_repetitive"]+=1
            continue
        cleaned_rows.append({"text": ct}); stats["cleaned"]+=1
    return cleaned_rows, stats

def read_data_auto(path: str, clean=True, min_quality=True):
    if path.lower().endswith(".txt"):
        rows = [{"text": ln.strip()} for ln in open(path,"r",encoding="utf-8") if ln.strip()]
    else:
        rows = read_jsonl(path)
    if clean or min_quality:
        rows, stats = validate_data_quality(rows)
        if stats["original"]>0:
            print(f"📊 Data quality: {stats['cleaned']}/{stats['original']} examples passed filtering")
            if stats["removed_empty"]: print(f"   Removed {stats['removed_empty']} empty examples")
            if stats["removed_short"]: print(f"   Removed {stats['removed_short']} too short examples")
            if stats["removed_long"]: print(f"   Removed {stats['removed_long']} too long examples")
            if stats["removed_repetitive"]: print(f"   Removed {stats['removed_repetitive']} repetitive examples")
    return rows

def write_json(path: str, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path,"w",encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def normalize(text: str) -> str:
    if not text: return ""
    t = re.sub(r'[\"""''«»…]', ' ', text)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

# ---------------- Sensors / Structure ----------------
SENSORS = ["question","cause_effect","example","compare","procedure","definition","affective","goal","insights"]

def build_stopwords(rows, top_n=80, min_doc_ratio=0.6):
    df=Counter(); total_docs=0
    for r in rows:
        total_docs+=1
        seen=set(tok(normalize(r.get("text",""))))
        for w in seen: df[w]+=1
    doc_thresh=max(1, int(total_docs*min_doc_ratio))
    tf=Counter()
    for r in rows:
        tf.update(tok(normalize(r.get("text",""))))
    sw=set()
    for w,_ in tf.most_common(top_n*3):
        if df[w]>=doc_thresh: sw.add(w)
    for w,n in tf.items():
        if len(w)<=2: sw.add(w)
    return sw

def sentence_struct_label(s: str):
    scores={k:0.0 for k in SENSORS}
    if "?" in s: scores["question"]+=1.0
    if re.search(r"(\b\d{1,2}\s*[)\.\-:])", s) or ("•" in s) or ("-" in s and re.search(r"\b\d", s)):
        scores["procedure"]+=1.0
    if re.search(r".{0,40}[:–—\-]\s", s):
        scores["definition"]+=1.0
    if re.search(r"\(|\)|\"", s):
        scores["example"]+=0.6
    if "/" in s or "|" in s or "->" in s or "<->" in s or "→" in s:
        scores["compare"]+=1.0
    if "!" in s or re.search(r"[!?]{2,}", s):
        scores["affective"]+=1.0
    if ";" in s or "=>" in s or re.search(r":\s*[^.]{10,}\.", s):
        scores["goal"]+=0.6
    commas = s.count(",") + s.count(";")
    if commas>=2: scores["cause_effect"]+=0.8
    if (len(tok(s))>=12 and ("," in s or ";" in s)) or re.search(r"\.\s*$", s):
        scores["insights"]+=0.5
    mx=max(scores.values()) if scores else 1.0
    if mx>0:
        for k in scores: scores[k]=scores[k]/mx
    return scores

def detect_sensors(text: str):
    sents = re.split(r"(?<=[\.!?])\s+", normalize(text))
    agg=Counter()
    for idx,s in enumerate(sents):
        sc=sentence_struct_label(s)
        if idx==len(sents)-1 and s:
            sc["insights"]=max(sc.get("insights",0.0), 1.0)
        for k,v in sc.items(): agg[k]+=v
    mx=max(agg.values()) if agg else 1.0
    return {k:(v/mx if mx>0 else 0.0) for k,v in agg.items()}

# ---------------- Sensor keyword bags ----------------
def build_sensor_keywords(rows, stopwords, per_sensor=160):
    bags={k:Counter() for k in SENSORS}
    for r in rows:
        text=normalize(r.get("text",""))
        sents=re.split(r"(?<=[\.!?])\s+", text)
        for s in sents:
            sc=sentence_struct_label(s)
            active=[k for k,v in sc.items() if v>0.0]
            if not active: continue
            toks=[w for w in tok(s) if w not in stopwords and not w.isdigit()]
            for a in active:
                bags[a].update(toks)
    return {k: [w for w,_ in bags[k].most_common(per_sensor)] for k in SENSORS}

# ---------------- Influence graph & token models ----------------
def build_influence_and_models(rows, stopwords):
    uni={k:Counter() for k in SENSORS}
    bi={k:defaultdict(Counter) for k in SENSORS}
    co=defaultdict(Counter); tot=Counter(); N=0
    for r in rows:
        text=normalize(r.get("text",""))
        sents=re.split(r"(?<=[\.!?])\s+", text)
        doc_active=set()
        for i,s in enumerate(sents):
            sc=sentence_struct_label(s)
            if i==len(sents)-1 and s:
                sc["insights"]=max(sc.get("insights",0.0), 1.0)
            active=[k for k,v in sc.items() if v>0.0]
            if not active: continue
            doc_active.update(active); N+=1
            toks=[w for w in tok(s) if w not in stopwords]
            if not toks: continue
            for a in active:
                uni[a].update(toks)
                bi[a]["<BOS>"].update([toks[0]])
                for j in range(len(toks)-1):
                    bi[a][toks[j]].update([toks[j+1]])
                bi[a][toks[-1]].update(["<EOS>"])
        for a in doc_active: tot[a]+=1
        for a in doc_active:
            for b in doc_active:
                if a==b: continue
                co[a][b]+=1
    graph={a:{} for a in SENSORS}
    if N>0:
        for a in SENSORS:
            for b in SENSORS:
                if a==b: continue
                c=co[a][b]; exp=(tot[a]*tot[b])/max(1,N)
                score=(c-exp)/max(1.0,exp) if exp>0 else 0.0
                w= 2/(1+math.exp(-score)) - 1
                graph[a][b]=round(w,4) if abs(w)>=0.05 else 0.0
    deltas={a:{} for a in SENSORS}
    for a in SENSORS:
        for b in SENSORS:
            if a==b: deltas[a][b]=1.0
            else: deltas[a][b]=round(cosine_counts(uni[a], uni[b]),4)
    MAX_UNI=1400; MAX_FAN=420
    models={s: {"uni": dict(uni[s].most_common(MAX_UNI)),
                "bi": {w1: dict(c.most_common(MAX_FAN)) for w1,c in bi[s].items()}}
            for s in SENSORS}
    return graph, deltas, models

# ---------------- Pause & style profiles ----------------
def learn_pause_stats(rows):
    lens=[]
    for r in rows:
        t=normalize(r.get("text",""))
        parts=re.split(r"[\.!?]+", t)
        for p in parts:
            w=len(tok(p))
            if 4<=w<=60: lens.append(w)
    if not lens: return {"mean": 13.0, "std": 3.0}
    mean=sum(lens)/len(lens)
    var=sum((x-mean)**2 for x in lens)/len(lens)
    std=max(1.0, var**0.5)
    return {"mean": round(mean,2), "std": round(std,2)}

def build_style_profiles(rows, stopwords, topk=140):
    cat_sents={k:[] for k in ["technical","story","academic","concise","product"]}
    for r in rows:
        t=normalize(r.get("text",""))
        for s in re.split(r"(?<=[\.!?])\s+", t):
            w=tok(s)
            if not w: continue
            if re.search(r"\d", s) or re.search(r"\b[A-Z]{2,}\b", s) or re.search(r"\([^)]{1,8}\)", s):
                cat_sents["technical"].append(s)
            if len(w)>=22 or '"' in s or "—" in s or "–" in s:
                cat_sents["story"].append(s)
            if ";" in s or s.count(",")>=2 or re.search(r"\[[0-9]+\]", s):
                cat_sents["academic"].append(s)
            if len(w)<=10:
                cat_sents["concise"].append(s)
            if "%" in s or "$" in s or "€" in s or re.search(r"\bv\d+(\.\d+)*\b", s):
                cat_sents["product"].append(s)
    prof={}
    for k, arr in cat_sents.items():
        bag=Counter()
        for s in arr:
            bag.update([w for w in tok(s) if w not in stopwords and not w.isdigit()])
        prof[k]=[w for w,_ in bag.most_common(topk)]
    return prof

# ---------------- Template banks ----------------
def build_banks_from_data(rows, sensors=None):
    if sensors is None: sensors = SENSORS
    banks = {s: {"count": 0, "frags": [], "steps": [], "step_frags": []} for s in sensors}
    sensor_ngrams = {s: Counter() for s in sensors}
    for row in rows:
        text = normalize(row.get("text", ""))
        if not text: continue
        text_tokens = tok(text)
        text_bigrams = set(extract_ngrams(text_tokens, n=2))
        for s in sensors:
            if s.lower() in text.lower():
                banks[s]["count"] += 1
                sensor_ngrams[s].update(text_bigrams)
                for m in re.finditer(r":\s*([^\.]{6,200})", text):
                    frag = m.group(1); banks[s]["frags"].append(frag)
                enum_matches = re.findall(r"(\d{1,2}\s*[)\.\-:]\s*[^\.]{3,120})(?=[\.;,\n]|$)", text)
                if enum_matches:
                    banks["procedure"]["steps"].append("\n".join(enum_matches))
                    for em in enum_matches:
                        st = re.sub(r"^\s*\d{1,2}\s*[)\.\-:]\s*", "", em).strip()
                        if len(st) >= 2: banks["procedure"]["step_frags"].append(st)
    def dedup_keep(arr, cap):
        seen=set(); out=[]
        for a in arr:
            k=re.sub(r"\s+"," ", str(a).strip())
            if k in seen: continue
            seen.add(k); out.append(a)
            if len(out)>=cap: break
        return out
    for s in banks:
        banks[s]["frags"] = dedup_keep(banks[s]["frags"], 140)
        banks[s]["steps"] = dedup_keep(banks[s]["steps"], 140)
        banks[s]["step_frags"] = dedup_keep(banks[s]["step_frags"], 280)
    return banks

# ---------------- Generation helpers ----------------
def softmax_counts(counter, temp=1.0):
    if not counter: return {}
    T=max(1e-3, float(temp))
    vals={k: (max(1e-9, v) ** (1.0/T)) for k,v in counter.items() if v>0}
    s=sum(vals.values()) or 1.0
    return {k: v/s for k,v in vals.items()}

def choose(dist):
    if not dist: return None
    r=random.random(); acc=0.0
    items=list(dist.items())
    for k,p in items:
        acc+=p
        if r<=acc: return k
    return items[-1][0]

def mix_uni(sensor_weights, models, temp):
    mix=Counter()
    for s,w in sensor_weights:
        md=models.get(s,{})
        if not md: continue
        for t,c in md.get("uni",{}).items(): mix[t]+= w*c
    return softmax_counts(mix, temp=temp)

def mix_bi(prev, sensor_weights, models, temp):
    mix=Counter()
    for s,w in sensor_weights:
        md=models.get(s,{})
        if not md: continue
        nxt=md.get("bi",{}).get(prev, {})
        for t,c in nxt.items(): mix[t]+= w*c
    return softmax_counts(mix, temp=temp)

def rep_penalize(dist, last_tokens, last_bigrams, rep_penalty, diversity_gamma=0.9):
    if not dist: return dist
    penalized={}; last_set=set(last_tokens[-16:]); last_bi=set(last_bigrams[-28:])
    last_tris=set()
    if len(last_tokens)>=2:
        for i in range(len(last_tokens)-2):
            last_tris.add((last_tokens[i], last_tokens[i+1], last_tokens[i+2]))
    prev=last_tokens[-1] if last_tokens else None
    for t,p in dist.items():
        q=p
        if t in last_set: q*=rep_penalty
        if prev is not None and (prev,t) in last_bi: q*=rep_penalty
        if t.isdigit(): q*=0.6
        if prev is not None and len(last_tokens)>=2:
            tri=(last_tokens[-2], last_tokens[-1], t)
            if tri in last_tris: q*=diversity_gamma
        penalized[t]=q
    s=sum(penalized.values()) or 1.0
    return {k: v/s for k,v in penalized.items()}

def expand_by_graph(scores, graph, top_k=4):
    from collections import Counter as C
    aug=C(scores)
    if not isinstance(graph, dict): return sorted(aug.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    for a,s in list(scores.items()):
        neigh = graph.get(a, {}) if isinstance(graph.get(a, {}), dict) else {}
        for b,w in neigh.items():
            if w>0: aug[b]+= s*w*0.5
    return sorted(aug.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

def harmony_target(weights, graph):
    from collections import Counter as C
    tar=C(weights)
    if isinstance(graph, dict):
        for a,s in weights.items():
            neigh = graph.get(a, {}) if isinstance(graph.get(a, {}), dict) else {}
            for b,w in neigh.items():
                tar[b]+= s*w*0.5
    s=sum(tar.values()) or 1.0
    return {k: v/s for k,v in tar.items()}

def blend(cur_list, tar_dict, alpha):
    cur=dict(cur_list); keys=set(cur.keys())|set(tar_dict.keys())
    out={k: (1-alpha)*cur.get(k,0.0) + alpha*tar_dict.get(k,0.0) for k in keys}
    s=sum(out.values()) or 1.0
    out={k: v/s for k,v in out.items()}
    return sorted(out.items(), key=lambda kv: kv[1], reverse=True)

def apply_dynamic_influence(sensor_weights, triggered, influence_graph, delta_sims, anti_strength, influence_alpha, delta_alpha, use_bridge):
    from collections import Counter as C
    cur=dict(sensor_weights); infl=C(cur)
    if isinstance(influence_graph, dict):
        for s,act in triggered.items():
            neigh = influence_graph.get(s, {}) if isinstance(influence_graph.get(s, {}), dict) else {}
            for t,w in neigh.items():
                infl[t]+= act*w
    for s,act in triggered.items():
        for t,sim in delta_sims.get(s,{}).items():
            if s==t: continue
            infl[t]+= delta_alpha*act*(sim-0.5)
    keys=set(cur.keys())|set(infl.keys())
    combined={k: cur.get(k,0.0)+influence_alpha*infl.get(k,0.0) for k in keys}
    combined={k: (0.0 if v<0 else v) for k,v in combined.items()}
    s=sum(combined.values()) or 1.0
    combined={k: v/s for k,v in combined.items()}
    if anti_strength>0 and len(combined)>=2 and isinstance(influence_graph, dict):
        top=sorted(combined.items(), key=lambda kv: kv[1], reverse=True)[:3]
        if len(top)>=2:
            a,wa=top[0]; b,wb=top[1]
            ab = influence_graph.get(a, {}).get(b, 0.0) if isinstance(influence_graph.get(a, {}), dict) else 0.0
            ba = influence_graph.get(b, {}).get(a, 0.0) if isinstance(influence_graph.get(b, {}), dict) else 0.0
            neg = ab + ba
            if neg < -0.2:
                if wb<=wa: combined[b]*=(1.0-0.5*anti_strength)
                else: combined[a]*=(1.0-0.5*anti_strength)
                if use_bridge:
                    best_c=None; best=-1e9
                    for c in SENSORS:
                        if c in (a,b): continue
                        ac = influence_graph.get(a, {}).get(c, 0.0) if isinstance(influence_graph.get(a, {}), dict) else 0.0
                        bc = influence_graph.get(b, {}).get(c, 0.0) if isinstance(influence_graph.get(b, {}), dict) else 0.0
                        sc=ac+bc
                        if sc>best: best=sc; best_c=c
                    if best_c: combined[best_c]=combined.get(best_c,0.0)+0.25*anti_strength
                s=sum(combined.values()) or 1.0
                combined={k: v/s for k,v in combined.items()}
    return sorted(combined.items(), key=lambda kv: kv[1], reverse=True)

# ---------------- Reflection & text helpers ----------------
def reflect(prompt, body_tokens):
    if not body_tokens: return prompt
    pt = tok(prompt); 
    if not pt: return prompt
    chunks = [" ".join(body_tokens[i:i+20]) for i in range(0, len(body_tokens), 20)]
    if not chunks: return prompt
    sims = [(s, cosine_counts(pt, tok(s))) for s in chunks]
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[0][0] if sims else prompt

def jaccard(a: set, b: set) -> float:
    if not a or not b: return 0.0
    return len(a & b)/max(1,len(a | b))

def adaptive_pick(frags, used_tokens, k=2, thr=0.78):
    out=[]
    for f in frags:
        ft=set(tok(f))
        if not out and jaccard(ft, used_tokens)<thr:
            out.append(f); used_tokens |= ft
        elif out and jaccard(ft, set(tok(out[-1])))<thr and jaccard(ft, used_tokens)<thr:
            out.append(f); used_tokens |= ft
        if len(out)>=k: break
    return out, used_tokens

def render_steps(step_frags, min_k=3, max_k=5):
    if not step_frags: return ""
    uniq=[]; seen=set()
    for s in step_frags:
        key=re.sub(r"\s+"," ", s.strip().lower())
        if key in seen: continue
        seen.add(key); uniq.append(s)
    random.shuffle(uniq)
    k = max(min_k, min(max_k, len(uniq)))
    pick = uniq[:k]
    scheme = random.choice(["numeric", "bullet", "dash"])
    lines=[]
    if scheme=="numeric":
        for i,st in enumerate(pick, start=1):
            lines.append(f"{i}) {st}")
    elif scheme=="bullet":
        for st in pick: lines.append(f"• {st}")
    else:
        for st in pick: lines.append(f"- {st}")
    return "\n".join(lines)

def split_into_sentences_by_len(tokens, target=18, jitter=6):
    sents=[]; cur=[]; next_cut = target + random.randint(-jitter,jitter)
    for t in tokens:
        cur.append(t)
        if len(cur)>=max(6, next_cut) or re.search(r"[\.!?]$", t):
            sents.append(" ".join(cur).strip()); cur=[]; next_cut = target + random.randint(-jitter,jitter)
    if cur: sents.append(" ".join(cur).strip())
    return sents

def clean_enumeration_dups(text: str) -> str:
    text=re.sub(r"(\b1[)\.\-].{0,60}\b2[)\.\-].{0,60}\b3[)\.\-].{0,60})\s*(\1)+", r"\1", text)
    text=re.sub(r"^\s*1[)\.\-]\s*1[)\.\-]", "1) ", text, flags=re.M)
    parts=[p.strip() for p in text.split(";")]
    seen=set(); uniq=[]
    for p in parts:
        key=re.sub(r"\s+", " ", p.lower())
        if key in seen: continue
        seen.add(key); uniq.append(p)
    return "; ".join(uniq)

def semantic_smoother(sentences, threshold=0.8):
    out=[]
    for s in sentences:
        toks=set(tok(s))
        if out and jaccard(toks, set(tok(out[-1])))>=threshold: continue
        out.append(s)
    return out

def rhythmic_punct(sentences):
    fixed=[]
    for s in sentences:
        words=tok(s); txt=" ".join(words)
        if len(words)>=28:
            mid=len(words)//2; txt=" ".join(words[:mid]) + ", " + " ".join(words[mid:])
        if not re.search(r"[\.!?]$", txt): txt=txt.rstrip()+ "."
        fixed.append(txt)
    return " ".join(fixed)

def apply_style(dist, style_profile, style_choice, factor=1.12):
    if style_choice=="auto": return dist
    lex=set(style_profile.get(style_choice, []))
    if not lex: return dist
    boosted={t: (p*(factor if t in lex else 1.0)) for t,p in dist.items()}
    s=sum(boosted.values()) or 1.0
    return {k: v/s for k,v in boosted.items()}

def auto_style_choice(blended_sensors, prompt):
    dom = blended_sensors[0][0] if blended_sensors else "definition"
    plen=len(tok(prompt))
    if dom in ("procedure","definition"): return "technical"
    if dom in ("affective","example"): return "story"
    if plen<=8: return "concise"
    return "academic"

def dynamic_tone_balance(style_choice, style_profiles, body_text, base_dist):
    counts=Counter(tok(body_text))
    tech=set(style_profiles.get("technical", []))
    story=set(style_profiles.get("story", []))
    tech_hits=sum(counts[w] for w in counts if w in tech)
    story_hits=sum(counts[w] for w in counts if w in story)
    adj=base_dist.copy()
    if tech_hits>story_hits*1.6 and style_choice!="story":
        for w in list(adj.keys()):
            if w in story: adj[w]*=1.08
    elif story_hits>tech_hits*1.6 and style_choice!="technical":
        for w in list(adj.keys()):
            if w in tech: adj[w]*=1.08
    s=sum(adj.values()) or 1.0
    return {k: v/s for k,v in adj.items()}

def dynamic_section_order(dyn_weights, prompt, body_text):
    order=[x for x,_ in dyn_weights[:5]]
    sents = re.split(r"(?<=[\.!?])\s+", body_text.strip())
    lens = [len(tok(s)) for s in sents if s.strip()]
    comma_density = sum(s.count(",") for s in sents)/max(1,sum(lens))
    avg_len = (sum(lens)/len(lens)) if lens else 0
    has_q = "?" in prompt
    if comma_density>0.03:
        for x in ["cause_effect","insights"]:
            if x in order:
                order.remove(x); order.insert(0,x)
    if avg_len<14:
        for x in ["procedure","definition"]:
            if x in order:
                order.remove(x); order.insert(0,x)
    if has_q and "question" in order:
        order.remove("question"); order.insert(0,"question")
    seen=set(); uniq=[]
    for x in order:
        if x in seen: continue
        seen.add(x); uniq.append(x)
    return uniq

def build_narrative(banks, dyn_order, used_tokens, max_units=4):
    paras=[]
    for sname in dyn_order:
        frags=banks.get(sname,{}).get("frags",[])
        if not frags: continue
        picks, used_tokens = adaptive_pick(frags, used_tokens, k=2, thr=0.74)
        if picks: paras.append(" ".join(picks))
        if len(paras)>=max_units: break
    return " ".join(paras), used_tokens

def intro_line(topic_hint): return " ".join(tok(topic_hint)) + "."
def outro_line(): return ""

MD_TITLES={"question":"❓","cause_effect":"🔄","example":"📎","compare":"🔁","procedure":"🔧","definition":"📘","affective":"🎨","goal":"🎯","insights":"💡"}

def build_markdown(order, banks, topic_hint, body, reflection, narrative_text):
    used_tokens=set(tok(body))
    md=[f"> ℹ️ **{reflection}**\n"]
    for sname in order:
        md.append(f"\n### {MD_TITLES.get(sname, sname)}")
        frags=banks.get(sname,{}).get("frags",[])
        step_frags=banks.get(sname,{}).get("step_frags",[])
        if sname=="procedure" and step_frags:
            md.append("\n" + render_steps(step_frags, min_k=3, max_k=5))
        elif frags:
            picks, used_tokens = adaptive_pick(frags, used_tokens, k=2, thr=0.78)
            md.append("\n" + (" ".join(picks) if picks else " ".join(tok(topic_hint))))
        else:
            md.append("\n" + " ".join(tok(topic_hint)))
    if narrative_text.strip():
        md.append("\n---\n"); md.append(narrative_text)
    md.append("\n---\n"); md.append(body); md.append(f"\n\n---\n\n{outro_line()}")
    return "\n\n".join(md).strip()

# ---------------- PTAI helpers ----------------
def _ptai_context_wants_metrics(prompt: str) -> bool:
    p = (prompt or "")
    num_hits = len(re.findall(r"\d+(\.\d+)?", p))
    has_pct = "%" in p
    return has_pct or num_hits >= 2

def ptai_enhance_dist(dist: dict, prompt: str, factor: float = 0.42):
    try:
        if _ptai_context_wants_metrics(prompt) or not isinstance(dist, dict) or not dist:
            return dist
        adj = {}
        for t, p in dist.items():
            q = p
            if isinstance(t, str):
                if re.fullmatch(r"\d+%", t) or re.fullmatch(r"\d{3,5}", t) or re.fullmatch(r"[A-Z]{2,6}", t):
                    q = p * factor
            adj[t] = q
        s = sum(adj.values()) or 1.0
        return {k: v/s for k, v in adj.items()}
    except Exception:
        return dist

def ptai_after_text(ans: str, prompt: str) -> str:
    try:
        if _ptai_context_wants_metrics(prompt): return ans
        a = re.sub(r"(;){2,}", ";", ans)
        a = re.sub(r"\s{2,}", " ", a).strip()
        return a
    except Exception:
        return ans

def ptai_remove_repetitions(text: str) -> str:
    try:
        text = re.sub(r"(\b[^.\n]{6,200}\b)(?:\s+\1){2,}", r"\1", text, flags=re.IGNORECASE)
        parts = [p.strip() for p in text.split(";")]
        seen=set(); uniq=[]
        for p in parts:
            key = re.sub(r"\s+"," ", p.lower())
            if key in seen: continue
            seen.add(key); uniq.append(p)
        return "; ".join([u for u in uniq if u])
    except Exception:
        return text

def ptai_semantic_soften(text: str, prompt: str) -> str:
    try:
        out = re.sub(r"\s+[–—]\s*", " - ", text)
        out = re.sub(r"\s{2,}", " ", out)
        return out
    except Exception:
        return text

# ---------------- PUL (Pattern Utilization Layer) ----------------
def build_pul_profiles(rows, stopwords, max_uni=900, max_bi_fan=320):
    ctx_uni = {s: Counter() for s in SENSORS}
    ctx_bi = {s: defaultdict(Counter) for s in SENSORS}
    struct_sigs = {s: Counter() for s in SENSORS}
    ctx_samples = {s: [] for s in SENSORS}

    for r in rows:
        t = normalize(r.get("text",""))
        if not t: continue
        sents = re.split(r"(?<=[\.!?])\s+", t)
        for s in sents:
            sc = sentence_struct_label(s)
            active = [k for k,v in sc.items() if v>0.0]
            if not active: continue
            toks = [w for w in tok(s) if w not in stopwords]
            if not toks: continue
            bigs = extract_ngrams(toks, 2)
            for a in active:
                ctx_uni[a].update(toks)
                if bigs:
                    ctx_bi[a]["<BOS>"].update([toks[0]])
                    for i in range(len(toks)-1):
                        ctx_bi[a][toks[i]].update([toks[i+1]])
                    ctx_bi[a][toks[-1]].update(["<EOS>"])
                for k,v in sc.items():
                    if v>0: struct_sigs[a][k]+=v
                ctx_samples[a].append(toks)

    profiles = {}
    for s in SENSORS:
        samples = ctx_samples[s]
        sim_vals = []
        if samples:
            centroid = ctx_uni[s]
            for sm in samples[:400]:
                sim_vals.append(cosine_counts(sm, centroid))
        mean_sim = (sum(sim_vals)/len(sim_vals)) if sim_vals else 0.0
        var = (sum((x-mean_sim)**2 for x in sim_vals)/len(sim_vals)) if sim_vals else 0.0
        std = var**0.5 if var>0 else 0.0
        thr = max(0.05, min(0.95, mean_sim - 0.5*std))
        ss = dict(struct_sigs[s])
        norm = sum(ss.values()) or 1.0
        ss = {k: (v/norm) for k,v in ss.items()}
        profiles[s] = {
            "context_uni": dict(ctx_uni[s].most_common(max_uni)),
            "context_bi": {w1: dict(c.most_common(max_bi_fan)) for w1,c in ctx_bi[s].items()},
            "struct_signature": ss,
            "counts": {"samples": len(samples)},
            "sim_stats": {"mean": round(mean_sim,4), "std": round(std,4), "thr": round(thr,4)}
        }
    return profiles

def pul_gate_scores(prompt: str, recent_tokens: List[str], pul_profiles: dict, meaning_space: dict=None) -> Dict[str, float]:
    prompt_tokens = tok(prompt) + list(recent_tokens[-32:])
    pt = Counter(prompt_tokens)
    sents = re.split(r"(?<=[\.!?])\s+", normalize(prompt or ""))
    prompt_struct = Counter()
    for s in sents:
        sc = sentence_struct_label(s)
        for k,v in sc.items(): prompt_struct[k]+=v
    N = sum(prompt_struct.values()) or 1.0
    prompt_struct = {k: v/N for k,v in prompt_struct.items()}

    gates = {}
    for s in SENSORS:
        prof = pul_profiles.get(s, {})
        cu = prof.get("context_uni", {})
        if not cu: 
            gates[s] = 0.5
            continue
        sim = cosine_counts(pt, cu)
        sig = prof.get("struct_signature", {})
        keys = set(prompt_struct) | set(sig)
        dot = sum(prompt_struct.get(k,0.0)*sig.get(k,0.0) for k in keys)
        na = math.sqrt(sum(prompt_struct.get(k,0.0)**2 for k in keys)) or 1.0
        nb = math.sqrt(sum(sig.get(k,0.0)**2 for k in keys)) or 1.0
        struct_match = dot/(na*nb)
        thr = prof.get("sim_stats", {}).get("thr", 0.2)
        gated_sim = 0.0 if sim < thr else sim
        g = 0.5*gated_sim + 0.5*max(0.0, struct_match)
        # Slightly favor sensors with higher meaning specificity
        if meaning_space and s in meaning_space:
            spec = meaning_space[s].get("specificity", 0.5)
            g *= (0.9 + 0.2*spec)  # stays in ~[0.9,1.1]
        gates[s] = max(0.0, min(1.0, g))
    return gates

def apply_pul_gate(dyn_list, gates: Dict[str,float], alpha: float):
    cur = dict(dyn_list)
    out = {}
    for s,w in cur.items():
        gate = gates.get(s, 0.5)
        out[s] = w * ((1.0 - alpha) + alpha * gate)
    s = sum(out.values()) or 1.0
    out = {k: v/s for k,v in out.items()}
    return sorted(out.items(), key=lambda kv: kv[1], reverse=True)

# ---------------- Meaning-Space (TRAIN) ----------------
def build_meaning_space(rows, stopwords, max_uni=1000):
    """
    For each sensor:
      - Build context centroid (uni counts).
      - Compute cross-sensor specificity = avg(1 - cosine with others).
      - Produce token weights combining local tf and inverse sensor-frequency.
    Returns: dict[sensor] -> { 'uni': {token: weight}, 'specificity': float, 'entropy': float }
    """
    ctx_uni = {s: Counter() for s in SENSORS}
    docs_per_token = Counter()  # across sensors
    samples = {s:0 for s in SENSORS}

    # Collect
    for r in rows:
        t = normalize(r.get("text","")); 
        if not t: continue
        sents = re.split(r"(?<=[\.!?])\s+", t)
        for s in sents:
            sc = sentence_struct_label(s)
            active=[k for k,v in sc.items() if v>0.0]
            if not active: continue
            toks=[w for w in tok(s) if w not in stopwords]
            stoks=set(toks)
            for a in active:
                samples[a]+=1
                ctx_uni[a].update(toks)
                for w in stoks: docs_per_token[w]+=1

    # Specificity and token weights
    meaning={}
    for a in SENSORS:
        # specificity
        sims=[]
        for b in SENSORS:
            if a==b: continue
            sims.append(cosine_counts(ctx_uni[a], ctx_uni[b]))
        mean_sim = (sum(sims)/len(sims)) if sims else 0.0
        specificity = max(0.0, min(1.0, 1.0 - mean_sim))

        # token weights by tf * idf_sensors
        total = sum(ctx_uni[a].values()) or 1.0
        dist = {t: c/total for t,c in ctx_uni[a].most_common(max_uni)}
        # idf over sensors
        max_df = max(1, max(docs_per_token.values()) if docs_per_token else 1)
        weights={}
        for t,p in dist.items():
            df = docs_per_token.get(t,1)
            idf = math.log(1.0 + (max_df/df))
            weights[t] = p * idf * (0.5 + 0.5*specificity)

        # normalize & entropy
        s=sum(weights.values()) or 1.0
        norm={k: v/s for k,v in weights.items()}
        H = -sum(v*math.log(max(v,1e-9)) for v in norm.values())
        meaning[a] = {"uni": norm, "specificity": round(specificity,4), "entropy": round(H,4), "samples": samples[a]}

    return meaning

def reweight_models_with_meaning(models: dict, meaning: dict, alpha: float=0.6):
    """
    Re-weight sensor token models using meaning-space token weights.
    - uni: count' = count * (1 + alpha * w_token)
    - bi : count' = count * (1 + alpha * mean(w_prev, w_next))
    """
    out={s: {"uni": dict(md.get("uni",{})), "bi": {w1: dict(c) for w1,c in md.get("bi",{}).items()}} for s,md in models.items()}
    for s, md in models.items():
        mw = meaning.get(s, {}).get("uni", {})
        # Uni
        for t,c in md.get("uni", {}).items():
            w = mw.get(t, 0.0)
            out[s]["uni"][t] = c * (1.0 + alpha * w)
        # Bi
        for w1, nxt in md.get("bi", {}).items():
            for t,c in nxt.items():
                wavg = 0.5*(mw.get(w1,0.0) + mw.get(t,0.0))
                out[s]["bi"][w1][t] = c * (1.0 + alpha * wavg)
    return out

# ---------------- PSR (Pattern Semantic Realigner) ----------------
def _mixture_bi(prev: str, dyn_list, gates: Dict[str,float], models: dict, temp: float=0.95):
    dyn_map = dict(dyn_list)
    mix = Counter()
    total=0.0
    for s in SENSORS:
        md = models.get(s, {})
        if not md: continue
        w = 0.5*dyn_map.get(s, 0.0) + 0.5*gates.get(s, 0.0)
        if w <= 0: continue
        nxt = md.get("bi", {}).get(prev, {})
        for t, c in nxt.items():
            mix[t] += w * c
            total += w * c
    if not mix: return {}
    T = max(1e-3, float(temp))
    vals = {k: (max(1e-9, v) ** (1.0/T)) for k, v in mix.items()}
    s = sum(vals.values()) or 1.0
    return {k: v/s for k, v in vals.items()}

def _auto_threshold(probs: dict):
    if not probs: return 0.0
    vals = sorted(probs.values(), reverse=True)[:32]
    if not vals: return 0.0
    med = vals[len(vals)//2]
    mean = sum(vals)/len(vals)
    H = -sum(p*math.log(max(p,1e-9)) for p in vals)
    scale = 0.5 + min(0.5, H / (len(vals)))
    return med * scale * 0.8

def _entropy(vec: Dict[str,float]):
    s = sum(vec.values()) or 1.0
    vals = [v/s for v in vec.values()]
    return -sum(v*math.log(max(v,1e-9)) for v in vals)

def _auto_psr_params(tokens, target_len, dyn_list, gates: Dict[str,float], base_strength: float):
    """Adapt threshold scale and adoption according to certainty and length progress."""
    length_ratio = (len(tokens)/max(1.0, float(target_len)))
    g = dict(gates); d = dict(dyn_list)
    max_gate = max(g.values()) if g else 0.0
    max_dyn  = max(d.values()) if d else 0.0
    Hg = _entropy(g) if g else 0.0
    Hd = _entropy(d) if d else 0.0
    # Certainty rises when concentration is high and entropy is low.
    conc = 0.5*max_gate + 0.5*max_dyn
    ent = 0.5*Hg + 0.5*Hd
    ent_norm = ent / max(1.0, math.log(len(g)+1.0) + math.log(len(d)+1.0))

    # Threshold scale: shorter-than-target => relax (lower) threshold to accept more tokens.
    thr_scale = (0.85 + 0.25*conc) * (0.75 + 0.5*length_ratio)
    thr_scale = max(0.55, min(1.25, thr_scale))

    # Adoption strength: if certainty high, be gentler; if low, be more assertive.
    adopt = base_strength * (0.75 + 0.5*(1.0 - ent_norm)) * (0.9 + 0.2*conc)
    adopt = max(0.15, min(0.95, adopt))

    # Similarity weight between prob & prompt sim: favor prob when certainty high.
    lam = 0.5 + 0.4*conc - 0.2*ent_norm  # ∈ ~[0.3, 0.9]
    lam = max(0.25, min(0.9, lam))

    return thr_scale, adopt, lam

def realign_tokens(tokens: List[str], prompt: str, dyn_list, gates: Dict[str,float], models: dict,
                   strength: float=0.6, temp: float=0.95, threshold_scale: float=1.0, mix_lambda: float=0.7, topk:int=12):
    if not tokens: return tokens
    prompt_tokens = tok(prompt)
    out=[]; prev="<BOS>"
    for i, t in enumerate(tokens):
        probs = _mixture_bi(prev, dyn_list, gates, models, temp=temp)
        if not probs:
            out.append(t); prev=t; continue
        p_t = probs.get(t, 0.0)
        thr = _auto_threshold(probs) * threshold_scale
        if p_t >= thr:
            out.append(t); prev=t; continue
        # pick candidate among topK by combined score (prob + prompt similarity)
        items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:max(4,topk)]
        best = t; best_score = -1e9
        for cand, p in items:
            sim = cosine_counts([cand], prompt_tokens)
            score = mix_lambda*math.log(max(p,1e-9)) + (1.0-mix_lambda)*sim
            if score>best_score:
                best_score=score; best=cand
        adopt = (random.random() < max(0.0, min(1.0, strength)))
        out.append(best if adopt else t)
        prev = out[-1]
    return out

# ---------------- Artifacts ----------------
def ensure_artifact_files(artifacts):
    os.makedirs(artifacts, exist_ok=True)
    for name, default in [
        ("graph.json", {}),
        ("pattern_deltas.json", {}),
        ("pattern_utilization.json", {"profiles": {}}),
        ("meaning_space.json", {"space": {}}),
    ]:
        path = os.path.join(artifacts, name)
        if not os.path.exists(path):
            with open(path,"w",encoding="utf-8") as f: json.dump(default, f, ensure_ascii=False, indent=2)

# ---------------- Main CLI ----------------
def main():
    ap=argparse.ArgumentParser(description="Pattern Trigger AI v5.2 — PUL + PSR + Meaning-Space")
    sub=ap.add_subparsers(dest="cmd")
    tr=sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--meaning-alpha", type=float, default=0.6, help="Strength of meaning-space reweighting (0..1)")
    inf=sub.add_parser("infer")
    inf.add_argument("--prompt", required=True)
    inf.add_argument("--artifacts", required=True)
    inf.add_argument("--len", type=int, default=90)
    inf.add_argument("--harmony", type=float, default=0.6)
    inf.add_argument("--rep-penalty", type=float, default=0.82)
    inf.add_argument("--seed", type=int, default=None)
    inf.add_argument("--temp", type=float, default=0.95)
    inf.add_argument("--trace", action="store_true")
    inf.add_argument("--trace-thought", action="store_true")
    inf.add_argument("--style-profile", type=str, default="auto", choices=["auto","technical","story","academic","concise","product"])
    inf.add_argument("--format", type=str, default="json", choices=["json","markdown","text"])
    inf.add_argument("--influence", type=float, default=0.6)
    inf.add_argument("--delta", type=float, default=0.45)
    inf.add_argument("--anti", type=float, default=0.6)
    inf.add_argument("--bridge", action="store_true")
    inf.add_argument("--diversity", type=float, default=0.35)
    inf.add_argument("--pul-alpha", type=float, default=0.6, help="PUL gate strength (0..1)")
    inf.add_argument("--realign-strength", type=float, default=0.6, help="PSR adoption strength (0..1)")
    inf.add_argument("--psr-auto", action="store_true", default=True, help="Enable adaptive PSR parameters")
    inf.add_argument("--psr-topk", type=int, default=12)
    inf.add_argument("--psr-temp", type=float, default=0.95)
    args=ap.parse_args()

    if args.cmd=="train":
        ensure_artifact_files(args.out)
        rows=read_data_auto(args.data)
        stopwords=build_stopwords(rows)
        sensor_keywords=build_sensor_keywords(rows, stopwords, per_sensor=160)
        graph, deltas, models = build_influence_and_models(rows, stopwords)
        pauses=learn_pause_stats(rows)
        style_profiles=build_style_profiles(rows, stopwords, topk=140)
        banks=build_banks_from_data(rows)

        # Token frequency balancing
        tokens = []
        for r in rows:
            text = normalize(r.get("text", ""))
            tokens.extend(tok(text))
        tf = Counter(tokens)
        weights = {t: 1.0 / (1.0 + (tf[t] ** 0.5)) for t in tf}

        # PUL + Meaning Space
        pul_profiles = build_pul_profiles(rows, stopwords)
        meaning_space = build_meaning_space(rows, stopwords)

        # Re-weight models using meaning-space before saving (does not remove info, only scales)
        models_reweighted = reweight_models_with_meaning(models, meaning_space, alpha=max(0.0, min(1.0, args.meaning_alpha)))

        # Save
        write_json(os.path.join(args.out,"stopwords.json"), sorted(list(stopwords)))
        write_json(os.path.join(args.out,"sensor_keywords.json"), sensor_keywords)
        write_json(os.path.join(args.out,"graph.json"), graph)
        write_json(os.path.join(args.out,"pattern_deltas.json"), deltas)
        write_json(os.path.join(args.out,"sensor_token_models.json"), models_reweighted)
        write_json(os.path.join(args.out,"pause_stats.json"), pauses)
        write_json(os.path.join(args.out,"style_profile.json"), style_profiles)
        write_json(os.path.join(args.out,"template_banks.json"), banks)
        write_json(os.path.join(args.out,"weights.json"), weights)
        write_json(os.path.join(args.out,"pattern_utilization.json"), {"profiles": pul_profiles})
        write_json(os.path.join(args.out,"meaning_space.json"), {"space": meaning_space})

        print(f"✅ Saved artifacts to {args.out}")
        print(f"   sensors={len(SENSORS)} | vocab={sum(len(models_reweighted[s]['uni']) for s in SENSORS)} | domains=1 | pause_mean={pauses['mean']} | pause_std={pauses['std']}")

    elif args.cmd=="infer":
        artifacts=args.artifacts
        ensure_artifact_files(artifacts)

        graph = json.load(open(os.path.join(artifacts, "graph.json"), "r", encoding="utf-8"))
        deltas=json.load(open(os.path.join(artifacts,"pattern_deltas.json"),"r",encoding="utf-8"))
        models=json.load(open(os.path.join(artifacts,"sensor_token_models.json"),"r",encoding="utf-8"))
        pauses=json.load(open(os.path.join(artifacts,"pause_stats.json"),"r",encoding="utf-8"))
        style_profiles=json.load(open(os.path.join(artifacts,"style_profile.json"),"r",encoding="utf-8"))
        banks=json.load(open(os.path.join(artifacts,"template_banks.json"),"r",encoding="utf-8"))
        weights=json.load(open(os.path.join(artifacts,"weights.json"),"r",encoding="utf-8"))
        pul=json.load(open(os.path.join(artifacts,"pattern_utilization.json"),"r",encoding="utf-8"))
        ms=json.load(open(os.path.join(artifacts,"meaning_space.json"),"r",encoding="utf-8"))
        pul_profiles = pul.get("profiles", {})
        meaning_space = ms.get("space", {})

        topic_hint=" ".join(tok(args.prompt)[:12])
        if args.seed is not None: random.seed(args.seed)

        # Initial sensor blending
        init_scores = detect_sensors(args.prompt)
        ranked = expand_by_graph(init_scores, graph, top_k=5)
        tar = harmony_target({s:sc for s,sc in ranked}, graph)
        dyn = blend(ranked, tar, alpha=max(0.0,min(1.0,args.harmony)))

        # Trigger map
        sents = re.split(r"(?<=[\.!?])\s+", normalize(args.prompt))
        trig=Counter()
        for s in sents:
            sc=sentence_struct_label(s)
            for k,v in sc.items(): trig[k]+=v
        mx=max(trig.values()) if trig else 1.0
        trig_act={k:(v/mx if mx>0 else 0.0) for k,v in trig.items()}

        memory = Counter()
        trace_log=[]
        style_choice = args.style_profile if args.style_profile!="auto" else auto_style_choice(dyn, args.prompt)

        PREV="<BOS>"; out=[]; last_bi=[]; target_len=args.len; steps=0

        # PUL gates (with meaning specificity)
        gates = pul_gate_scores(args.prompt, out, pul_profiles, meaning_space=meaning_space) if pul_profiles else {s:0.5 for s in SENSORS}
        dyn = apply_pul_gate(dyn, gates, alpha=max(0.0, min(1.0, args.pul_alpha)))

        while len(out) < target_len and steps < target_len*2:
            if pul_profiles and (steps==0 or steps % 12 == 0):
                gates = pul_gate_scores(args.prompt, out, pul_profiles, meaning_space=meaning_space)
                dyn = apply_pul_gate(dyn, gates, alpha=max(0.0, min(1.0, args.pul_alpha)))

            dyn = apply_dynamic_influence(dyn, trig_act, graph, deltas, args.anti, args.influence, args.delta, args.bridge)
            uni = mix_uni(dyn, models, args.temp)
            bi  = mix_bi(PREV, dyn, models, args.temp)

            mix = Counter()
            for t,p in uni.items():
                wf = weights.get(t, 1.0)
                s = math.log(max(1e-4, p)) + math.log(max(1e-4, wf))
                mix[t] += 0.35 * math.exp(s)
            for t,p in bi.items():
                wf = weights.get(t, 1.0)
                s = math.log(max(1e-4, p)) + math.log(max(1e-4, wf))
                mix[t] += 0.65 * math.exp(s)

            ssum=sum(mix.values()) or 1.0
            dist={k: v/ssum for k,v in mix.items()}

            if args.diversity > 0.0:
                alpha = max(0.0, min(0.99, args.diversity))
                probs = [p ** (1.0 - alpha) for p in dist.values()]
                Z = sum(probs) or 1.0
                dist = {k: probs[i]/Z for i,k in enumerate(dist.keys())}

            dist = apply_style(dist, style_profiles, style_choice, factor=1.12)
            dist = dynamic_tone_balance(style_choice, style_profiles, " ".join(out[-60:]), dist)
            dist = rep_penalize(dist, out, last_bi, args.rep_penalty, diversity_gamma=0.9)
            dist = ptai_enhance_dist(dist, args.prompt)

            nxt=choose(dist)
            if args.trace_thought:
                trace_log.append({
                    "step": steps,
                    "prev": PREV,
                    "top_sensor": dyn[0][0] if dyn else None,
                    "pul_gate_top": max(gates.items(), key=lambda kv: kv[1])[0] if gates else None,
                    "sampled": nxt
                })
            if not nxt or nxt=="<EOS>": break
            if out: last_bi.append((out[-1], nxt))
            out.append(nxt); PREV=nxt; steps+=1
            if len(nxt)>=4: memory[nxt]+=1

        # ---- Adaptive PSR ----
        if args.realign_strength > 0.0 and len(out) >= 2 and pul_profiles:
            if args.psr_auto:
                thr_scale, adopt, lam = _auto_psr_params(out, args.len, dict(dyn), gates, base_strength=args.realign_strength)
                out = realign_tokens(out, args.prompt, dict(dyn), gates, models,
                                     strength=adopt, temp=args.psr_temp, threshold_scale=thr_scale,
                                     mix_lambda=lam, topk=max(4,args.psr_topk))
            else:
                out = realign_tokens(out, args.prompt, dict(dyn), gates, models,
                                     strength=args.realign_strength, temp=args.psr_temp,
                                     threshold_scale=1.0, mix_lambda=0.7, topk=max(4,args.psr_topk))

        # Post-assembly
        body_tokens = out[:]
        sents=split_into_sentences_by_len(body_tokens, target=int(pauses.get("mean",14)), jitter=int(max(2,pauses.get("std",4))))
        sents=semantic_smoother(sents, threshold=0.8)
        body=rhythmic_punct(sents)
        body=clean_enumeration_dups(body)

        order=dynamic_section_order(dyn, args.prompt, body)
        narrative_text, _used = build_narrative(banks, order, set(tok(body)), max_units=4)
        reflection = reflect(args.prompt, body_tokens)

        final_md=build_markdown(order, banks, topic_hint, body, reflection, narrative_text)
        final_md = ptai_after_text(final_md, args.prompt)
        final_md = ptai_remove_repetitions(final_md)
        final_md = ptai_semantic_soften(final_md, args.prompt)

        answer=" ".join([intro_line(topic_hint), body, outro_line()]).strip()

        if args.format=="markdown":
            out_json={"answer_markdown": final_md}
            if args.trace_thought: out_json["thought"]=trace_log
            print(json.dumps(out_json, ensure_ascii=False, indent=2))
        elif args.format=="text":
            out_json={"answer": answer}
            if args.trace_thought: out_json["thought"]=trace_log
            print(json.dumps(out_json, ensure_ascii=False, indent=2))
        else:
            out_json={"prompt": args.prompt, "answer": answer, "predicted_domain":"ai"}
            if args.trace: out_json["sensors"]=detect_sensors(args.prompt)
            if args.trace_thought: out_json["thought"]=trace_log
            print(json.dumps(out_json, ensure_ascii=False, indent=2))

        print("🔍 Checking output integrity...")
        if "answer" in out_json and len(out_json["answer"]) > 10:
            print(f"✅ Inference successful — output length: {len(out_json['answer'])}")
        elif "answer_markdown" in out_json and len(out_json["answer_markdown"]) > 10:
            print(f"✅ Inference successful — markdown length: {len(out_json['answer_markdown'])}")
        else:
            print("⚠️ Weak or empty output detected.")
    else:
        ap.print_help()

if __name__ == "__main__":
    main()
