#!/usr/bin/env python3
"""Generate 200 diverse unseen HK/Mandarin queries, run true on-policy INT4 ONNX inference,
pace-inject them into the live Cloudflare Worker/D1 (`session_hash="dpo_eval_batch"`),
and pull them back via `/api/export`.

Guarantees strict zero-overlap with `eval_mini.jsonl` (65) and `colloquial_cache.json`
so `eval_mini` remains a clean unseen test set and positive items hit `localModel`.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
REPO_ROOT = V2_DIR.parents[1]
ONNX_DIR = V2_DIR / "exports" / "hf_release_t5gemma2_hk_cantonese"
WORKER_URL = "https://cantonese-telemetry-worker.cklkslee.workers.dev"
TOKEN_FILE = REPO_ROOT / "cloudflare_worker" / ".export_token.local"
SESSION_HASH = "dpo_eval_batch"

# 180 diverse Mandarin sentences + 20 authentic HK negatives (dish/landmark/Cantonese)
RAW_POSITIVE_QUERIES: list[str] = [
    # Dining / 茶餐廳 / Dim Sum (35)
    "老板，给我来一份叉烧双拼饭",
    "这杯奶茶可以去冰吗",
    "麻烦给我加一点辣椒油",
    "我们三个人，请问需要等位多久",
    "请问这里有没有儿童座椅",
    "我要一杯热鸳鸯，不要加糖",
    "这个汤里面有没有放花生",
    "我过敏，不能吃海鲜和虾",
    "这道菜是现做的还是提前做好的",
    "麻烦帮我换一个干净的碗",
    "请问餐具和纸巾在哪里拿",
    "这个套餐包含饮料吗",
    "帮我把牛排煎到七成熟",
    "我想再加一碗白米饭和一份青菜",
    "不好意思，你上错菜了，我点的不是这个",
    "这个可以做不辣的吗",
    "请问现在还有早餐供应吗",
    "我要两笼虾饺和一份肠粉",
    "这里的奶茶茶味很浓，真好喝",
    "麻烦把账单分开算一下",
    "请问这里需要收服务费吗",
    "我们可以打包剩下的菜吗",
    "我要一瓶常温的矿泉水",
    "这杯咖啡太苦了，能给点糖浆吗",
    "请问这里几点开始午市套餐",
    "我想预定今晚七点四个人的位置",
    "门口排队的号码怎么领取",
    "这个甜品是不是太甜了",
    "麻烦帮我把桌子擦一下",
    "这碗面可以换成河粉或者米粉吗",
    "我想买两个菠萝包带走吃",
    "请问有推荐的招牌菜吗",
    "这盘烧鸭卖完了吗",
    "请帮我拿一个打包盒和吸管",
    "我刚吃完，等会儿再结账",
    # Transport / MTR / Bus / Taxi / Airport (35)
    "请问去铜锣湾应该从哪个出口出去",
    "这辆巴士会经过尖沙咀码头吗",
    "师傅，我要去旺角朗豪坊",
    "请问从这里打车到太平山顶大概要多少钱",
    "我把手机落在出租车上了，怎么办",
    "请问机场快线在哪里买票",
    "这张地铁单程票怎么使用",
    "下一站是不是金钟站",
    "麻烦帮我把行李放进车尾",
    "请问去海洋公园要坐几号线",
    "这里可以叫到网约车吗",
    "请问红绿灯前面可以左转吗",
    "我赶飞机，麻烦您开快一点",
    "去西九龙高铁站走哪条路不堵车",
    "请问这个巴士站还有最后一班车吗",
    "我坐过站了，要怎么坐回去",
    "请问这趟船几点开航",
    "电梯坏了吗，有扶手电梯吗",
    "请问停车场收费怎么计算",
    "我需要在哪里办理登机手续",
    "登机口在哪个航站楼",
    "请问行李托运超重怎么付费",
    "去深圳湾口岸的直通巴士在哪儿坐",
    "司机，在前面银行门口停一下",
    "请问这个路口可以掉头吗",
    "去迪士尼要提前换乘吗",
    "我忘了拍八达通卡，怎么办",
    "请问港铁末班车是几点钟",
    "这里离最近的公交站远不远",
    "走路过去大概需要二十分钟吗",
    "请问有直达中环码头的轮渡吗",
    "我的行李箱拉链坏了",
    "请问过关排队现在要很久吗",
    "麻烦帮我叫一辆出租车",
    "请问去南丫岛的船票多少钱一张",
    # Shopping / Electronics / Clothing / Pharmacy (30)
    "请问这件外套可以试穿吗",
    "这条裤子的裤脚太长了，能帮忙改吗",
    "你们有没有大一码的黑色",
    "这个款式是今年新款还是去年的",
    "请问买满多少钱可以享受会员折扣",
    "这双运动鞋穿起来有点挤脚",
    "有没有更透气的纯棉袜子",
    "请问这台手机支持香港的电话卡吗",
    "我要买一个英标的电源转换插头",
    "这个充电宝可以带上飞机吗",
    "请问保修期是多长时间",
    "如果买回去不合适，几天内可以换货",
    "麻烦帮我开一张正式发票",
    "请问这里可以寄快递回内地吗",
    "这盒感冒药每天吃几次",
    "有没有不犯困的止咳糖浆",
    "我想买几贴止痛膏药",
    "这个护肤品适合敏感肌使用吗",
    "麻烦给我拿一瓶未开封的新货",
    "请问今天有没有第二件半价的活动",
    "这个包是真皮做的吗",
    "有没有小一点的手提袋帮我装一下",
    "这款耳机现在有现货吗",
    "我想看看柜台里那块手表",
    "请问这个眼镜框可以免费调整吗",
    "这里的价格已经包含税了吗",
    "帮我把价格标签剪掉吧",
    "我想比较一下这两个牌子的区别",
    "这件毛衣洗了会不会缩水",
    "请问结账排队是在这边吗",
    # Hotel / Stay / Laundry (20)
    "我预订了今晚的双人房，姓陈",
    "请问可以提前办理入住吗",
    "明天我想延迟到下午两点退房",
    "房间的空调好像有点不太冷",
    "请问无线网络的密码是多少",
    "麻烦帮我多送两张浴巾和一副牙刷",
    "我的房卡消磁了，打不开门",
    "请问早餐是在几楼吃",
    "退房以后可以把行李寄存在前台吗",
    "我想把这几件衣服拿去干洗",
    "房间里没有热水，能派人来看看吗",
    "隔壁房间太吵了，能帮我换一间吗",
    "请问楼下有没有自助洗衣房",
    "我可以再多要一个枕头吗",
    "帮我叫一下明天早上七点的叫醒服务",
    "请问这里的插座电压是多少伏",
    "附近有没有二十四小时便利店",
    "退房的时候需要交还押金收据吗",
    "请问健身房和游泳池什么时候开放",
    "能不能帮我把这封信寄出去",
    # Payment / Banking / Telecom (15)
    "请问微信支付和支付宝都能用吗",
    "我只带了现金，能找零钱吗",
    "这张信用卡刚才刷不过去，能再试一次吗",
    "请问附近哪里有自动取款机",
    "我想去银行兑换一些港币零钱",
    "这张电话卡流量用完了怎么续费",
    "为什么我的手机突然没有信号了",
    "请问可以只收一百块面值的纸币吗",
    "这个账单是不是多算了一份饮料",
    "我转账给你了，你看看收到没有",
    "请问港币和人民币今天汇率是多少",
    "可以帮我打印一张消费小票吗",
    "这里不支持银联卡付款吗",
    "我的八达通余额不够了，怎么退卡",
    "请问开通国际漫游要怎么收费",
    # Medical / Weather / Emergency (15)
    "我有点头晕和发烧，请问附近有诊所吗",
    "刚才不小心扭到脚了，需要买点冰袋",
    "请问药店晚上几点关门",
    "明天好像要挂八号风球了",
    "外面下好大的雨，你有带雨伞吗",
    "今天湿度太高了，衣服一直晾不干",
    "天气预报说明天会降温",
    "我的护照丢了，应该去哪家警察局报案",
    "不好意思，我迷路了，能帮我指一下路吗",
    "我的钱包不见了，麻烦帮我查看监控",
    "这里有没有充电的地方，我手机快没电了",
    "请问最近的家医院怎么走",
    "我胃有点不舒服，想喝点温水",
    "小朋友走丢了，请帮忙广播找人",
    "外面刮大风，窗户一定要关紧",
    # Social / Work / Everyday Conversation (30)
    "你今天什么时候下班，一起去吃晚饭吧",
    "我晚一点才能到，你们先点菜不用等我",
    "最近工作好忙，每天都要加班",
    "这个周末你有空吗，我们去爬山吧",
    "好久不见，你最近过得怎么样",
    "不好意思，我刚才没看到你的消息",
    "明天早上九点我们开会讨论这个方案",
    "这个文件我等会儿发到你邮箱里",
    "你说的那个地方我从来没去过",
    "能不能帮我照一张合影",
    "我听不太懂你在说什么，能再说一遍吗",
    "真不好意思，让你等了这么久",
    "我们就在地铁站便利店门口见面吧",
    "我现在正在路上了，大概十分钟就到",
    "我觉得这个主意挺不错的",
    "你别担心，这件事我来想办法",
    "我明天要早起赶火车，今晚得早点睡",
    "刚才那部电影真是太好看了",
    "你的广东话说得真好听，我想跟你学",
    "这周末我想在家里好好休息一下",
    "你先忙吧，等你有空再联系我",
    "我把钥匙忘在家里了，进不去门",
    "帮我看看头发后面乱不乱",
    "今天真是倒霉，出门就踩到水坑了",
    "不要急，慢慢来，时间还来得及",
    "他刚才已经回家去了",
    "这件事情其实没那么复杂",
    "我觉得价格有点太贵了，再看看别家吧",
    "你有没有看到我的黑色背包",
    "谢谢你刚才帮我提这么重的东西",
]

RAW_NEGATIVE_QUERIES: list[str] = [
    "乾炒牛河配凍檸茶",
    "酥皮叉燒包",
    "瑤柱蛋白炒飯",
    "椒鹽鮮魷",
    "西多士",
    "沙嗲牛肉公仔麵",
    "太古廣場",
    "中環街市",
    "油麻地廟街",
    "大澳漁村",
    "紅磡體育館",
    "昂坪纜車",
    "香港科學館",
    "而家幾點鐘",
    "唔好意思借過下",
    "今日真係好熱呀",
    "我唔識講廣東話",
    "呢個點賣㗎",
    "幫我睇下呢件衫",
    "聽日一齊飲茶啦",
]


def apply_no_repeat_ngram(logits: np.ndarray, seq: list[int], n: int = 3) -> None:
    if n <= 1 or len(seq) < n - 1:
        return
    prefix = seq[-(n - 1) :]
    for i in range(len(seq) - n + 1):
        if seq[i : i + n - 1] == prefix:
            logits[seq[i + n - 1]] = -1e9


class OnnxInt4Rewriter:
    def __init__(self, release_dir: Path) -> None:
        self.tok = Tokenizer.from_file(str(release_dir / "tokenizer.json"))
        self.bos_id = self.tok.token_to_id("<bos>") or 2
        self.eos_id = self.tok.token_to_id("<eos>") or 1
        self.num_layers = 18
        self.head_dim = 256
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.enc = ort.InferenceSession(str(release_dir / "onnx" / "encoder_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(release_dir / "onnx" / "decoder_model_quantized.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.enc_outs = [o.name for o in self.enc.get_outputs()]
        self.dec_outs = [o.name for o in self.dec.get_outputs()]

    def rewrite(self, text: str) -> str:
        enc = self.tok.encode(text, add_special_tokens=True)
        ids = enc.ids[:64]
        mask = enc.attention_mask[:64]
        input_ids = np.array([ids], dtype=np.int64)
        attn_mask = np.array([mask], dtype=np.int64)
        max_new = min(48, max(8, int(np.ceil(len(text) * 1.4)) + 4))
        cross_kvs = dict(zip(self.enc_outs, self.enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})))
        empty_kv = np.zeros((1, 1, 0, self.head_dim), dtype=np.float32)
        past = {
            **{f"past_self_k_{i}": empty_kv for i in range(self.num_layers)},
            **{f"past_self_v_{i}": empty_kv for i in range(self.num_layers)},
        }
        cur_ids = np.array([[self.bos_id]], dtype=np.int64)
        full_seq = [self.bos_id]
        gen: list[int] = []
        for step in range(max_new):
            feed: dict[str, Any] = {
                "input_ids": cur_ids,
                "position_ids": np.array([[step]], dtype=np.int64),
                "encoder_attention_mask": attn_mask,
                **cross_kvs,
                **past,
            }
            outs = self.dec.run(None, feed)
            step_logits = outs[0][0, -1, :].copy()
            apply_no_repeat_ngram(step_logits, full_seq, 3)
            nxt = int(np.argmax(step_logits))
            if nxt == self.eos_id:
                break
            gen.append(nxt)
            full_seq.append(nxt)
            cur_ids = np.array([[nxt]], dtype=np.int64)
            for name, val in zip(self.dec_outs[1:], outs[1:]):
                if name.startswith("present_self_k_"):
                    past[name.replace("present_self_k_", "past_self_k_")] = val
                elif name.startswith("present_self_v_"):
                    past[name.replace("present_self_v_", "past_self_v_")] = val
        return self.tok.decode(gen, skip_special_tokens=True).strip()


def post_event(inp: str, out: str, stage: str) -> int:
    body = json.dumps({
        "input_text": inp,
        "model_output": out,
        "stage": stage,
        "model_version": "v2.2.0",
        "session_hash": SESSION_HASH,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{WORKER_URL}/api/collect",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Origin": "https://micklee17.github.io",
            "User-Agent": "cantonese-dpo-eval/1.0",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 2:
                time.sleep(15)
                continue
            raise
    return 0


def main() -> int:
    # 1. Anti-leakage checks
    eval_items = [json.loads(ln) for ln in (REPO_ROOT / "cantonese_converter_research" / "eval_mini.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    eval_inputs = {x["input"].strip() for x in eval_items}
    cache_raw = json.loads((REPO_ROOT / "assets" / "data" / "colloquial_cache.json").read_text(encoding="utf-8"))
    cache_keys = set(cache_raw.keys()) if isinstance(cache_raw, dict) else set()

    sys.path.insert(0, str(V2_DIR))
    from g2p_validator import safe_s2t  # noqa: E402

    seen: set[str] = set()
    positives: list[str] = []
    for q in RAW_POSITIVE_QUERIES:
        qt = q.strip()
        if qt in seen:
            continue
        if qt in eval_inputs or safe_s2t(qt) in eval_inputs:
            print(f"DROP overlap eval_mini: {qt}")
            continue
        if qt in cache_keys or safe_s2t(qt) in cache_keys:
            print(f"DROP overlap cache: {qt}")
            continue
        seen.add(qt)
        positives.append(qt)

    negatives: list[str] = []
    for q in RAW_NEGATIVE_QUERIES:
        qt = q.strip()
        if qt in seen or qt in eval_inputs:
            continue
        seen.add(qt)
        negatives.append(qt)

    all_queries = [(q, "localModel") for q in positives] + [(q, "localModel") for q in negatives]
    print(f"Anti-leakage OK: {len(positives)} positives + {len(negatives)} negatives = {len(all_queries)} unique queries", flush=True)

    # 2. On-policy INT4 ONNX inference (matches deployed browser weights)
    print("Loading deployed INT4 ONNX v2.2.0...", flush=True)
    rewriter = OnnxInt4Rewriter(ONNX_DIR)
    events: list[tuple[str, str, str]] = []
    t0 = time.perf_counter()
    for idx, (q, stage) in enumerate(all_queries):
        pred = rewriter.rewrite(safe_s2t(q))
        events.append((q, pred, stage))
        if (idx + 1) % 25 == 0 or idx == 0:
            print(f"  [infer {idx+1}/{len(all_queries)}] {q} -> {pred}", flush=True)
    print(f"Inference complete in {time.perf_counter()-t0:.1f}s", flush=True)

    # 3. Pace-inject into real Cloudflare Worker/D1 (1.35s spacing -> ~44 req/min < 60/min limit)
    print(f"Injecting {len(events)} events into Cloudflare Worker/D1 (session_hash={SESSION_HASH})...", flush=True)
    ok_count = 0
    for idx, (q, pred, stage) in enumerate(events):
        st = post_event(q, pred, stage)
        if st == 202:
            ok_count += 1
        if (idx + 1) % 40 == 0 or idx + 1 == len(events):
            print(f"  [inject {idx+1}/{len(events)}] ok={ok_count} last_status={st}", flush=True)
        if idx + 1 < len(events):
            time.sleep(1.35)

    # 4. Pull back via /api/export (silently reading EXPORT_TOKEN)
    token = TOKEN_FILE.read_text(encoding="utf-8").strip()
    pulled: list[dict[str, Any]] = []
    cursor = 0
    while True:
        req = urllib.request.Request(
            f"{WORKER_URL}/api/export?since_id={cursor}&limit=1000",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "cantonese-dpo-eval/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8")
        batch = [json.loads(ln) for ln in body.splitlines() if ln.strip()]
        if not batch:
            break
        pulled.extend(batch)
        cursor = int(batch[-1]["id"])
        if len(batch) < 1000:
            break

    batch_rows = [r for r in pulled if r.get("session_hash") == SESSION_HASH]
    out_dir = HERE / "curated_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dpo_batch_raw.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in batch_rows) + "\n", encoding="utf-8")
    print(f"PULLED BACK {len(batch_rows)} rows (session_hash={SESSION_HASH}) -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
