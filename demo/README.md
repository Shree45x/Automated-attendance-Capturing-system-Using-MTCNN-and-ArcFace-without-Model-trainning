# Live face recognition demo

A browser demo of the enroll → match pipeline, built to **show how accurate the
system actually is** rather than just print a score.

From the repo root, `start.bat` (Windows) or `./start.sh` (macOS/Linux) creates
the virtual environment on first run, starts the server and opens the browser.
Or run it directly:

```bash
facenv/Scripts/python.exe demo/app.py
```

Then open <http://localhost:5000>. Models load in a background thread (~5s
warm, longer on first run); the header pill turns green when they're ready.

## The flow

1. **Register** — enter a name, then choose **Live camera** or **Upload photos**
   (both are offered on the welcome page too).
   - *Live camera* opens with a 5-second "Get ready" screen — time to read
     what's about to happen — then walks you through 10 (or 15) face angles:
     straight, left, right, chin up/down, shoulder tilts, smile, closer. A
     face-guide oval shows where to sit, each shot has a 2-second countdown
     ring so there's time to move, and a missed detection retries that same
     angle once instead of silently losing it.
   - *Upload photos* takes 10–15 images of the one person. They're sent one at
     a time with live progress, and each file that fails says why.
2. **Anyone else?** — "Yes" loops back to step 1 for the next person; "No"
   moves on. Repeat as many times as needed.
3. **Session file** — every face was MTCNN-cropped and embedded as it arrived,
   so the gallery is already built. Download it as `.pkl`; it's also saved to
   this device automatically.
4. **Live test** — recognition on a timer with the full accuracy panel.

**Every step can be revisited.** Each has a "← Back" button, the step bar at
the top is clickable, and the browser's own Back/Forward buttons move between
steps. Steps 2–4 need at least one registered person — that's the only rule, so
no jump can land on a broken state. Leaving mid-capture asks first; photos
already taken are kept. Reloading returns you to the same step.

Coming back later: the welcome screen offers **Restore** for the session saved
on this device, **Continue** for one still open on the server, or **Import**
for a `.pkl` file.

## Same logic as `main.py`

`pipeline.py` reproduces `main.py` exactly for everything that affects a
score: MTCNN detection, 20% box padding, the `preprocess_face` chain (adaptive
gamma → eye-alignment rotation → Y-channel histogram equalisation), ArcFace via
`DeepFace.represent(detector_backend="skip")`, L2 normalisation, and the match
rule — a person's score is the **max** cosine similarity over their enrolled
embeddings. The threshold starts at main.py's **0.45**.

Camera shots, uploaded photos, and recognition frames all go through that one
code path. ArcFace vectors are only comparable when crop geometry and lighting
normalisation match, so there is deliberately no second way to produce one.

## Duplicate people — one face, two names

If the same person registers as "Aryan" and again as "Aryan K", main.py would
flip between the two names at random and split their attendance. After every
registration the gallery is checked for this, and flagged pairs show up in
steps 1–4 with three choices: **keep one name** (merge the other's embeddings
into it), the reverse, or **"Different people"** (twins, lookalikes — stop
flagging this pair). Merging moves stored embeddings as-is; nothing is
recomputed, and detection/recognition are untouched.

### How the flag is decided

`ratio` = mean similarity *between* the two names ÷ each name's own
cohesion. In words: *are B's photos as close to A's as A's photos are to each
other?* Around 1.0 means the embeddings can't tell them apart. A pair is
flagged when **ratio ≥ 0.88 and centroid cosine ≥ 0.60**.

The cutoff was calibrated, not guessed, on `raw_dataset`: each student's
photos split in half stood in for one person under two names (540 splits),
every pair of different students for different people (576 comparisons):

| Rule | Catches same person | Falsely flags different people |
|---|---|---|
| raw cosine, mean ≥ 0.50 | 77.8% | 1.56% |
| centroid ≥ 0.70 | 94.3% | 0.52% |
| ratio ≥ 0.88 | 98.5% | 0.35% |
| **ratio ≥ 0.88 and centroid ≥ 0.60** | **98.5%** | **0.00%** |

Why a plain similarity cutoff doesn't work: with this pipeline, **different**
students already have raw cross-similarity around 0.3–0.5, and the best single
photo match between two different students has a median of 0.471 — above the
0.45 recognition threshold. So "would main.py confuse them?" is true for most
pairs and can't be the test. Dividing by each person's own cohesion is what
separates them.

Limits worth knowing: the calibration set is only 9 people. The 1.5% it misses
came from the two lowest-cohesion registrations (0.44 and 0.47) — scattered,
poorly-lit photo sets are the hard case. Dataset halves mix photos taken months
apart, so a same-session re-registration should score higher than these
numbers suggest.

## Where the `.pkl` lives

**On the user's device, never on the server.** The server keeps each
visitor's gallery in memory, keyed by a session cookie, and writes nothing to
disk. Sessions expire after 4 hours idle.

The saved copy uses **IndexedDB** — per-browser, persistent across reloads,
no size problems (a 10-person session is ~200 KB). "Different people"
decisions are saved with it. There's a "Remember this session on this device"
toggle for shared computers.

Why not key it by IP address: IPs rotate (DHCP, mobile data, VPN), and a
college or office NAT puts hundreds of people behind one address — person A
would load person B's faces. It would also need server-side storage, which is
the thing we're avoiding.

What IndexedDB doesn't cover: switching browsers or devices, or clearing site
data. That's what **Download .pkl** is for — the file is the portable copy. It
holds embeddings only (so it stays `face_embd.py`-compatible), which means
"Different people" decisions don't travel with it.

## Security: uploaded `.pkl` files

`pickle.load()` on user-supplied bytes is **remote code execution** — a
crafted `.pkl` can run any command on the server. So:

- The device copy is stored and restored as **JSON**, which can't execute.
- `.pkl` **import** goes through `RestrictedUnpickler`, which only allows the
  numpy types an embedding file legitimately contains. Anything else raises.
- Every imported embedding is validated: 512 finite floats, re-normalised.

The exported `.pkl` has the same structure `face_embd.py` writes
(`{name: [ndarray(512,), ...]}`), so it drops straight into `main.py`. The
production `student_embeddings.pkl` also imports cleanly.

## The accuracy panel

`/api/recognize` returns the **full ranked score list** for everyone
registered, not just the winner:

- **Bars for every identity**, with the threshold drawn across them.
- **Margin** — gap to the next *different* person. 0.60 vs a runner-up at 0.58
  is a coin flip; 0.60 vs 0.20 is certain.
- **Ground truth** ("who is in front of the camera?") turns scores into real
  accuracy. The **impostor** option is the only way to measure false accepts.
- **Threshold slider re-scores every past test without re-running the model**,
  and the sweep curve shows accuracy at every threshold from 0.20–0.80.

**Cohesion** (mean similarity among one person's own images) flags a weak
registration before you test: below ~0.55, re-shoot with better light.

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/status` | model warmup state |
| `GET` | `/api/session` | people, counts, cohesion, flagged duplicates |
| `POST` | `/api/session/reset` | empty this visitor's gallery |
| `POST` | `/api/enroll` | `{person_id, images:[dataURL]}` — camera and upload |
| `POST` | `/api/recognize` | `{image}` → per-face ranked scores |
| `DELETE` | `/api/person/<id>` | drop one person |
| `POST` | `/api/person/merge` | `{source, target}` — same person, keep target |
| `POST` | `/api/duplicates/dismiss` | `{a, b}` — different people, stop flagging |
| `GET` | `/api/session/export.pkl` | download, main.py-compatible |
| `GET` | `/api/session/export.json` | what IndexedDB stores (+ dismissals) |
| `POST` | `/api/session/import` | `{json, dismissed?}` or `{pkl_b64}` |

## Notes for hosting

- `getUserMedia` only works on `localhost` or `https` — TLS is mandatory.
- Flask's dev server is for local use; put it behind `waitress` or `gunicorn`.
- Sessions are in-process memory, so run **one worker** (or move sessions to
  Redis before scaling out). All TF inference is serialised behind a lock.
