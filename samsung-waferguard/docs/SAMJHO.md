# WaferGuard samjho (Hinglish)

Gate-check aur final panel me har module bina notes ke samjhana padta hai. Ye file usi ke liye hai.

## 1 line me
Wafer map par defect ka pattern pehchano, pata lagao kaunsa upstream chamber zimmedar hai,
saboot ke saath 8D report banao, aur action sirf insaan approve kare.

## Flow
1. `data/wafer_maps.py` - WM-811K maps ko 64x64x3 (pass, fail, radius) banata hai, disk par memmap.
2. `data/fab_context.py` - asli dataset me route/sensor history nahi hai, isliye **synthetic** banate hain.
3. `features/skew.py` - har tool ki ghadi alag hai. PM khatam hone par pressure step aata hai; usko MES
   time se slide karke match karte hain (cross-correlation). Jo lag best match de wahi offset.
4. `features/telemetry.py` - rolling 15 min / 60 min drift features, phir `merge_asof(by=chamber, tolerance=30s)`.
5. `models/` - CNN. 3 head: classify (7 class), reconstruct (naya pattern pakadne ko), severity.
6. `agent/graph.py` - OBSERVE, HYPOTHESISE, VERIFY, RE-EVALUATE, DRAFT.
7. `api/` - FastAPI + approval token + audit hash chain.

## Panel ke sawal
**Detection tool root cause kyun nahi?** INSP-11 sirf dekhta hai. Defect upstream (etch/CVD/litho/CMP)
me bana. Route me INSP se pehle wale step hi candidate hote hain, aur Pydantic validator INSP/TEST reject karta hai.

**Focal Loss?** `FL = -alpha (1-p)^gamma log p`. p=0.95 (aasaan) par loss lagbhag 400x kam ho jata hai,
p=0.2 (mushkil) par sirf 1.6x. Isliye lakhon "none" wafers rare Scratch ko dabate nahi. gamma=0 = weighted CE.

**MSE mask kyun?** Wafer gol hai, image chauras. Bahar ke pixels hamesha 0, unhe ginne se error
artificially kam dikhta aur wafer size par depend karta.

**Radial density me total dies se divide kyun?** Bahar ke ring me dies zyada hote hain; raw count
se sab kuch "edge heavy" lagta.

**Lot-wise split kyun?** Ek lot ke wafers milte-julte hain. Train aur test dono me ho to score jhootha accha aata.

**Lift?** Us chamber se +-4h me guzre lots me pattern ka hissa / poori fab me pattern ka hissa. 4x = chaar guna zyada.

**Falsification?** Kam se kam ek doosre suspect ko number ke saath galat sabit karo
(lift <= 1.2 ya sensor drift z < 3). Warna dossier block.

**Hold kab recommend?** Do saboot saath: yield gira ho AUR sensor drift ho. Warna MONITOR.

**Circuit breaker?** 3 lagatar fail -> OPEN (turant error), 30s baad HALF_OPEN me ek trial.

**Audit chain?** har line me `hash = SHA256(prev_hash + payload)`. Beech ki line badlo to chain tootti hai.
Limitation: aakhri lines kaat do to sirf file se pata nahi chalta.

**Grad-CAM?** Aakhri conv feature maps ko class ke weight se jod do, positive hissa lo, 64x64 par upsample.
Humare network me classifier ek linear layer hai, isliye weight hi gradient ke barabar hai.

## Sabse important sach (khud se bolna)
Sensor, routing, PM aur root cause **hamne banaye hain**. Agent ki accuracy ka matlab hai "daala hua
signal dhoondh paata hai", asli fab me itna accurate hoga ye saabit nahi hota.

## Khud karke dekho
1. `python -m waferguard.cli serve` chalao, `eval_sets/investigations.jsonl` se ek lot_id daalo.
2. Trace padho aur har step ka code `agent/graph.py` me dhoondho.
3. `tests/unit/test_model.py` me focal loss test badal kar dekho kya fail hota hai.
4. `artifacts/audit/audit.jsonl` ki ek line edit karo aur `verify-audit` chalao.
