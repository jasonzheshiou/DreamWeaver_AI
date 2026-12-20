# DreamWeaver AI — Story Wall

A fully local, offline, **voice-driven storytelling companion** for a young child.
A child speaks into a **USB microphone**; a local language model decides whether he
wants to talk or wants a picture; a text-to-image model paints the scene; an
**HDMI projector** displays it on the wall and plays the character's spoken reply
back through its own built-in speakers — over the same HDMI cable.

**The picture then moves.** The still is handed to a local image-to-video model and
comes back as a five-second clip that carries **its own synchronised audio**, played
on the same wall — with nothing unloaded and no round trip outside the machine (§4).

No cloud calls. No accounts. No telemetry. Everything runs on one machine.

> **⚠ About this repository — content policy**
> This repository is an **architecture and design documentation only**.
> Due to copyright concerns — the third-party model weights (each under its own
> licence and not redistributable here), GPL-3.0 components in the image pipeline,
> and private family content in recorded audio and generated images — **no source
> code, prompts, persona text, configuration files, or generated content are
> published in this repository.** Only the system design, the measured performance
> data, and the reasoning behind each decision are shared.

---

## 1. The hardware foundation: AMD "Strix Halo" with 128 GB unified memory

The entire design is only possible because of one platform choice: an
**AMD Ryzen AI Max+ 395 ("Strix Halo")** mini PC — 16C/32T Zen 5 CPU with the
**Radeon 8060S iGPU (gfx1151, RDNA 3.5)** and **128 GB LPDDR5X unified memory**.

Why this matters:

| Property | Value | Consequence |
|---|---|---|
| Usable unified memory | ~122 GiB | Five AI models stay **resident in GPU-addressable memory at the same time** |
| GTT aperture (GPU-visible RAM) | ~123 GiB | There is **no VRAM wall** — the GPU addresses system RAM directly |
| Measured RAM bandwidth | ~215 GB/s | This, not capacity, is the real speed ceiling (vs ~2.4 TB/s on desktop HBM) |
| Models resident together | **5** (speech, language, TTS, image, video) | Only unified memory makes an animated turn possible at all |
| Fixed VRAM carve-out | 0.5 GiB (none needed) | The iGPU simply reads/writes the shared pool |

A discrete 24 GB graphics card **cannot run this design at all** — the model set
(~85 GiB GPU-addressed when all five are resident) would not fit. This is a hard
architectural limit, not a tuning problem. Conversely, bandwidth is what makes an
image take ~8.5 s rather than ~1 s and a five-second animated clip ~90 s rather
than a few seconds, which in turn shapes the entire interaction design (§8).

Host stack: Ubuntu LTS, ROCm 7.1 userspace. The LLM and speech-to-text run on the
**Vulkan (RADV)** stack; the TTS, image and video pipelines run in **ROCm**
containers, one per model so any of them can be released independently.

Peripherals:

| Device | Role |
|---|---|
| USB microphone | Child's voice input; its physical mute-style button doubles as a push-to-talk trigger (exposed as an input event) |
| HDMI projector | The "wall": video **and** audio both travel over one HDMI cable — the projector's built-in speakers are the character's voice |
| Console TTY switch | The projector takes a dedicated virtual terminal (tty3) with its own compositor, so the main desktop is never disturbed |

---

## 2. System topology

```
                 USB microphone (voice in + physical button)
                                  |
                  +---------------+----------------+
                  |                                |
            wake-word listener              push-to-talk variant
         (continuous capture, VAD)          (button press -> turn)
                  |
        speech segments -> ASR node (loopback :8055)
                  |          Whisper large-v3-turbo, Vulkan
             transcript
                  |
                  v
              THE ROUTER (turn)  -------------------------------+
                  |                |                           |
             LLM node :8090   TTS node :8056              image job
         Qwen3.6-35B-A3B    Qwen3-TTS 1.7B                  |
         GGUF Q4_K_XL       bf16, ROCm ctr                  v
                  |                |                   ComfyUI :8188 (container)
                  |                |                   Z-Image-Turbo, bf16
                  |                |                           |
                  |                |     the still becomes the first frame
                  |                |                           v
                  |                |                   ComfyUI :8189 (container)
                  |                |                    MiniMax H3, image -> video
                  |                |                   2 distilled steps, ~90 s
                  v                v                           |
               local audio playback  <--- sentences stream in as generated
                  |                                           |
                  v                                           v
             +----------------------  WALL  ----------------------+
             |  compositor + media player on tty3, local IPC      |
             |  + ambient replay supervisor: wall never idle (§6) |
             |  HDMI  ---> projector  ---> wall image + speakers  |
             +----------------------------------------------------+
```

Every internal link is loopback HTTP or a Unix socket on the machine itself.
**Nothing binds a routable address** — the security posture is enforced by
binding, not trust, since none of the inference servers have authentication.

---

## 3. The model runtime: which models, what quant, how much memory

All figures below were **measured on the reference machine**, not from spec sheets.
Total model footprint on disk: ~51 GB for the story path, plus **~88 GB** for the
video model — **~139 GB** in all.

| Stage | Model | Precision / quantization | Served by | Disk | GPU-resident memory | Measured latency |
|---|---|---|---|---|---|---|
| **Speech → text** | Whisper large-v3-turbo | GGML FP16 | whisper-style server, Vulkan | 1.6 GB | ~2 GiB | **0.23 s** per 6 s clip |
| **Intent + language (LLM)** | Qwen3.6-35B-A3B (MoE, ~3B active) | GGUF **UD-Q4_K_XL** (4-bit K-quant, unlimited-decay mix) | llama.cpp server, Vulkan, mmap disabled | 23 GB | **22.7 GiB** (weights + KV cache) | prefill 1594 tok/s @512 tok; **61.65 tok/s** decode |
| **Text → speech** | Qwen3-TTS 1.7B (voice-design) | **BF16** | Python HTTP server in ROCm container | 4.3 GB | ~4 GiB | RTF **0.86–0.94** warm; 11 s model load |
| **Text → image** | Z-Image-Turbo (Lumina2 family) + mandatory distilled-step LoRA | **BF16** throughout (UNet ~11.5 GiB + Qwen3-4B text encoder ~7.5 GiB), CFG locked at 1.0, 8 steps | ComfyUI in ROCm container | 20 GB | **~19 GiB** | **8.5 s** at 1024×576; 13.3 s at 1280×720; ~24 s cold first image |
| **Image → video (animation)** | MiniMax H3 (DiT, joint video+audio latent) + 2-step distilled flow LoRA | **BF16** weights, ~57.5 GiB of them; guidance-free (CFG 1.0); 2 steps; 24 fps | A **second** ComfyUI container, own port, own weights | 88 GB | ~57 GiB (aggregate with all five up: **84.7 GiB GTT**) | **90.0 s** for 5.17 s of clip at 864×480; **204.2 s** for the same clip at 4 steps |

Quantization notes:

- **Q4_K_XL** was chosen for the LLM as the quality/size sweet spot for a 35B MoE;
  because it is served with memory mapping disabled (a gfx1151-specific driver
  pathology above 64 GB), the whole 22.7 GiB is pinned resident in the GTT
  aperture for the entire session.
- The image model's distillation LoRA is what allows **8 sampling steps**;
  without it the model wants 20–50 steps and the interaction budget collapses.
  Classifier-free guidance is fixed at 1.0 because the turbo variant is
  guidance-distilled — anything higher silently doubles latency.
- The TTS model runs in BF16 on ROCm; a per-shape warm-up is performed at load so
  no child ever waits on the first-call solver search.
- The video model's text encoder is a 32B vision-language model truncated to its
  50 language layers and exported without the final LM norm; the loader must be
  told it is *that* encoder. A generic equivalent fails at tokenize time, not at
  load time — which is the kind of failure that reads as "the server is down".
- Video and audio are **one joint latent** decoded by two different VAEs from one
  sampler pass. There is no such thing as a silent render: dropping the audio
  decoder still runs the joint diffusion, so the sound is never free and the
  video and audio flow schedules must always move together.

### Total memory budget (everything resident, wall up, mid-animation)

| | |
|---|---|
| GPU-addressed (GTT) in use | **84.7 GiB** of ~123 GiB |
| System RAM available at the worst measured moment | **14.9 GiB** of 122 GiB |
| System RAM available with the story set released | **119 GiB** |
| Models resident simultaneously | **5** |

The video model is what changed this budget: it roughly doubles the resident
footprint and leaves less than 15% of the machine free at the peak of a render.
Two consequences are architectural, not cosmetic. First, the **order** in which
the heavyweights come up matters — loading the image node and the video node
concurrently from cold produced a global out-of-memory kill of the image process
(container exit 137), so both launchers now detect the other and refuse or warn,
and story mode brings them up in a fixed pre-warmed order (§4). Second, turning
story mode off is a real release: measured **15 → 119 GiB** available, which is
what lets the same box serve as a general-purpose model host instead.
`story stop` does it, and **nothing runs at boot**; the machine is an ordinary
computer until story mode is deliberately started.

---

## 4. The animation node: the picture moves

The still is not the end of a turn. Every drawn scene is also handed to a fifth
service: a second ComfyUI container on loopback **:8189** running **MiniMax H3**, an
image-to-video diffusion transformer that emits **video and audio as one joint
latent**. The clip therefore arrives already carrying its own sound — no separate
audio pass, no muxing step, and nothing is stopped or restarted to make it.

Why a second container instead of one more workflow in the image node: the two models
share nothing (different text encoder, different VAEs, different sampler contract), and
a shared node means one crash takes the picture path down with it. Separate containers
can be released independently, which is what makes the memory tenancy in §3
workable.

### What the model fixes, and what the design chose

| Setting | Value | Who fixes it | Consequence |
|---|---|---|---|
| Frame rate | **24 fps** | the model | not a parameter at all |
| Frame count | snaps **up** to a `17n+5` frame grid | the model | a "5 second" clip is really **124 frames / 5.17 s** (17×7+5) |
| Canvas | multiples of **32**, snapped up and reported | the design | **864×480** for story turns |
| Classifier-free guidance | **1.0, hard** | the model | it is distilled and guidance-free; above 1.0 it **aborts** instead of degrading quietly |
| Sampling steps | **2** (distilled 2-step flow) | the design | the reason an in-turn clip is affordable at all |
| Flow schedule | video **12.0** / audio **3.0** | the model's defaults | the transformer derives the audio schedule from the video one — **moving one alone desynchronises sound from picture** |
| Audio | always on | the model | removing the audio decoder still runs joint diffusion: **sound is never free** |

### The cost model, measured

Render cost is predictable *before* rendering, which is the only reason a budget can be
enforced on a machine with this little headroom:

```
tokens  ~=  (W/16) x (H/16) x latent_t
latent_t = 2                        for <= 5 frames
         = ((frames-5) // 17) x 5 + 2   otherwise
```

Warm renders, 4 steps, otherwise idle box:

| Canvas | Clip | Tokens | Time |
|---|---|---|---|
| 768×448 | 39 f / 1.62 s | 16,128 | **38.3 s** |
| 768×448 **+ first frame** | 39 f | 16,128 | **130.6 s** |
| 1344×768 | 39 f / 1.62 s | 48,384 | **136.2 s** |
| 864×480 | 124 f / 5.17 s | 59,940 | **204.2 s** |
| 864×480 | 158 f / 6.58 s | 76,140 | **306–881 s** (2.4× spread) |
| 1344×768 | 124 f / 5.17 s | 149,184 | **3183 / 3203 / 3273 s** |

Two facts in that table are load-bearing:

- **Conditioning on an image costs real time** — 3.4× at the same canvas (38.3 s →
  130.6 s). The story pipeline pays it deliberately: it is what makes *her* picture
  move rather than an unrelated one that merely resembles it.
- **Cost per token rises with size**: 2.4 s/1k at 16k → 2.8 at 48k → 3.4 at 60k →
  4.0–4.7 at 76k. Gently superlinear, exactly as a linear feed-forward with quadratic
  attention should behave. **Beyond roughly 100k tokens the model stops applying**:
  149k cost **21.3 s/1k**, about four times worse than extrapolation, because the
  configuration no longer fits in memory. The safe ceilings are therefore
  **864×480 × 5.17 s (60k)** and **1344×768 × 1.62 s (48k)**; high definition at five
  seconds is unusable on this box.

The failure above the ceiling is not subtle. From the per-step log: step 1 took **6
seconds**, step 2 took **12 minutes 45 seconds**. Step 1's activation buffer fit; from
step 2 the peak activation buffer did not, the machine began paging, and every later
step streamed weights from disk (5.7 GiB of the process swapped out, ~48 GiB of
anonymous host RSS). This was **not** a neighbour stealing memory — ruled out by
timeline: the general-purpose engine had exited 34 hours earlier and the story stack was
down throughout. The model is simply too large for the box at that canvas.

### 2 steps instead of 4: the measurement that made the feature

At the story canvas the reference 4-step render takes **204.2 s**. The distilled
2-step schedule renders the same 864×480, 124-frame clip in **90.0 s**, the figure
the render log repeats turn after turn. **That 2.3× is the difference between a
three-and-a-half-minute wait and a turn a four-year-old will sit through.** It is the
whole reason animation lives inside the turn rather than beside it.

### Pre-warming: paying the cold cost where nobody is watching

A cold video node must first bring ~57.5 GiB of weights into the aperture; measured
cold start is **~100–141 s**. That bill is paid at story start, when nobody is waiting,
by rendering two throwaway outputs in a fixed order: one small image (512×288, 8 steps,
**38 s**) then one very small clip (448×256, 39 frames, 2 steps, **90.1 s**). The end
state — **84.7 GiB of GTT in use, 14.9 GiB of RAM available, all five models resident**
— is the floor from which every real turn then runs warm.

### Experiments already run, and what is still open

| Test | Result |
|---|---|
| Image node and video node loaded concurrently from cold | **Failed hard** — global OOM kill of the image process, container exit 137. Both launchers now detect the other; the fixed pre-warm order is what makes coexistence safe once warm. |
| Allow memory-mapped weights, expecting file-backed pages the kernel can reclaim | **Failed.** Weights were file-backed for about 15 s (22.8 GiB) and then converted to anonymous pages anyway. |
| int8 weight-only quantisation on this stack | Not recommended: supported upstream only under a different torch/CUDA build; here it degrades to eager dequantisation. |
| A smaller fp8 checkpoint (19.5 GiB vs 37.5) | Untested — needs a 19.5 GB download. |
| **fp8 weight dtype on the checkpoint already on disk** | **Untested, and the next thing to try** — halves the GPU copy with no download. |
| Growing swap from 8 GB to 40 GB | Rejected as a fix: it would let an oversized configuration finish, slowly. Swap is not a speed lever. |

---
## 5. One turn, in measured order

Speech in → answer out on the warm system:

| t | what happens |
|---|---|
| 0.00 s | capture ends (energy-gated), audio handed to ASR |
| 0.23 s | transcript available |
| ~1.1 s | first LLM token |
| ~1.6 s | the router already knows the *intent* branch (it parses the streaming JSON incrementally, not at the end) |
| talk branch | sentences are pushed to the speech queue as they complete; speaking starts ~2 s |
| draw branch | a "painting…" overlay goes up on the projector; rendering begins |
| 10.1 s | image appears on the wall |
| 10.4 s | first spoken sentence of the character's comment plays over HDMI audio |
| ~17 s | turn complete |

The ordering is deliberate: for a *draw* request the picture is composited
**first** and only then described — a description of a picture that appears three
seconds later reads as a lie to a child.

### The same turn, with the picture moving

Five animated turns measured end to end:

| t | what happens |
|---|---|
| 0.23 s | transcript available |
| ~1.1 s | first LLM token; by ~1.6 s the intent branch is already known |
| **10–12 s** | the still appears on the wall |
| **10.4–11.7 s** | the character speaks her line over HDMI audio |
| ~12 s | the still is handed to the animation node; the wall **holds the picture**, no spinner, no blackout |
| ~102 s | clip ready — **90.0 s** of rendering |
| ~104 s | the clip plays, carrying its own audio |
| **117.5 / 118.4 / 122.4 / 123.2 / 124.3 s** | turn complete; the microphone is re-armed |

The sequence — **picture, then voice, then motion** — is a rule, not a coincidence.
A moving clip shown before the character has described it reads as a different toy;
two minutes of silence on a still reads as being ignored. Nothing is unloaded to
make the animation, and the microphone stays deaf for the whole of it (§8).

A turn that overlaps the next one is not faster: two turns that were allowed to run
over each other took **211 s** against **124 s** for one clean turn, and left
garbage in the conversation. The lock in §8 is what keeps that from happening.

---

## 6. Ambient life: what the wall does while nobody is talking

The wall is never a black screen, and it is never left frozen on the last frame of a
finished clip. Its idle content is decided by a single question — **is anyone listening?**
— and the answer is a three-owner priority, enforced by one supervisor so the wall can
only ever have one writer:

| Situation | What the wall shows | Why |
|---|---|---|
| A turn is in flight | the turn owns the wall outright | the supervisor must not stamp an older still over a story being born — a defect found by eye, not by log ("stuck at the girl waving") |
| Microphone armed **and audible** | the **silent still** of her newest story | the half-duplex rule: the wall makes no sound while the mic is open, and a still is the honest "I am listening" state |
| Microphone off, muted at the device, or idle | her **newest animation, replayed on loop** | the room stays alive while she decides what to ask for, and a replay interrupts nothing |

### A lit microphone is not a listening one

The mute control is a button on the microphone itself, and it is **invisible to
software**. Measured while muted: the volume control still read **0.79 with no muted
flag**, the capture device exposed **no switch at all**, and the audio server still
reported an **open input stream** — a software check would have said "listening". The
only thing that changed was the signal: one second of capture peaked at **0.0%**,
against a measured room floor of **1.3–3.5%** and a speech gate at 3.5%.

So the supervisor does not ask the operating system whether the microphone is on; it
**listens to it**. While a listener is armed it samples one second of input; two
consecutive silent samples mean the wall resumes replay, and a single audible sample
stops it again within seconds. The probe fails *safe*: if the measurement cannot be
taken at all, the supervisor assumes the microphone **is** live and the wall falls
silent. The system would rather look asleep than talk over a listening ear.

---
## 7. The intent contract (design, not code)

Each turn, the LLM must return exactly one small JSON object (schema-enforced
server-side, strict mode) with three fields:

1. **`intent`** — an enum: `talk` | `draw` | `redraw`. Typed as an enum on purpose:
   the router needs a branch, not a suggestion.
2. **`voice_line`** — what the character says out loud, Mandarin, ≤30 words
   (Mandarin because the TTS voice design is Mandarin; English input emerges as
   unread romanisation).
3. **`image_prompt`** — English, only for `draw`/`redraw` (the image model's text
   encoder performs far better in English; mixing the two language choices is the
   easiest way to break the system silently).

If the child's utterance was itself a drawing request, a flag forces the draw
branch regardless of the model's classification — a hedging model can never
swallow the child's request.

**Animation is deliberately not part of this contract.** There is no field for it
and no branch: every scene that gets drawn also gets animated. Asking a language
model to judge which of a four-year-old's pictures deserve to move produces a
policy nobody can debug, and the render is cheap enough (§4) that the answer is
always "all of them".

---

## 8. Design rules that came from measurement

1. **She only hears the room while idle.** The listener is blocked for the whole
   turn — the mic is physically deaf while her own voice comes out of the
   projector speakers in front of it (self-hearing otherwise loops forever).
2. **Never let the ASR see silence.** It invents fluent sentences from nothing, so
   every capture path has an energy gate first.
3. **The character never draws on her own initiative.** Naming an animal or
   describing the day must come back as *talk*, inviting the child to draw it
   himself — a toy that paints everything becomes a television.
4. **Nothing persists about previous pictures.** Each request is answered on its
   own terms; no image ever feeds back into the models.
5. **The fast path is resident; anything slow queues — *unless the wait is the
   point*.** This rule used to read "video is a separate system sharing only the
   GPU, never a stage inside a turn". Measurement reversed it: at 4 steps an
   animated turn cost ~250 s and the rule held; at the distilled **2 steps** it
   costs ~120 s, the cold-load peak that once OOM-killed the image node moved into
   a pre-warm nobody watches, and *the picture moving* became the thing the child
   is waiting for. Long-form work still queues, and still never inside a turn (§10).
6. **One turn at a time, enforced at both ends.** Overlapping turns measured
   **211 s** against **124 s**. The listener discards segments while a turn holds
   the lock, and a new turn refuses to start while a live one holds it.
7. **The wall must not be able to prompt itself.** Her own stories come out of
   projector speakers a metre from the microphone. Unguarded, the listener
   transcribed the character's voice as a confident request (**98.3% peak**, in a
   language nobody in the house speaks) and started a second turn on top of the
   first. Rule 6 is the fix, and it is why the microphone stays deaf for the whole
   turn rather than resuming between stages.
8. **Every new behaviour has a switch and degrades to the old one.** The ambient
   replay, the mute probe, the self-voice guard and the animation stage can each be
   turned off independently, and each falls back to the previous behaviour instead
   of failing — which is what made it safe to add five things to a system a child
   uses daily.

---

## 9. Display and audio output path

- Story mode moves the console to a dedicated virtual terminal and runs a
  lightweight **compositor plus a media player** there. Getting that terminal is
  racy: the session manager respawns a login prompt about two seconds after the
  switch, so a plain "switch, then start" loses — the wall takes the terminal by
  *conflicting* with the login service rather than by beating it to it.
- Privileges are split deliberately: the **wall and the system listener** are
  root-owned (they need a virtual terminal and an input device), while the **model
  containers, the ambient supervisor and the wake listener** are rootless user
  services. Arming and disarming her listening therefore needs no password, and a
  full teardown needs exactly one.
- The router talks to the media player through a **Unix-socket IPC**: show image,
  play clip, loop it, overlay progress text, clear. Two ordering rules came out of
  measurement rather than documentation: a load request can be *accepted* while the
  file is silently rejected, so the reply is checked; and a displayed still leaves
  the player paused, so un-pausing **after** the load is what stops the wall from
  freezing on frame zero.
- **One HDMI cable carries both the picture and the character's voice** to the
  projector's built-in speakers — no separate audio wiring, and the audio output
  device is the projector's HDMI endpoint.
- No autologin kiosk: the machine stays a normal desktop; the wall is explicitly
  started and torn down.

---

## 10. The same node as a long-form pipeline

One generation tops out near **15 seconds**, so a minute of film is a **shot list**.
The video host therefore has a second life, wholly separate from the Story Wall: a
planner renders each shot in sequence, then concatenates them losslessly — every shot
shares canvas, frame rate and codec, so stitching never re-encodes.

| Design point | What it means |
|---|---|
| Shots chain by **last frame** | the previous shot's final frame becomes the next shot's first frame: continuity is carried by pixels, not by memory |
| **Re-describe the characters in every prompt** | a chained frame carries the *picture* forward, not a name and not narrative state — one film's haircut shot was still followed by a shot of the same child with hair |
| Camera behaviour is prompt-level | the same shot is rendered as separate variants (steadicam, static tripod, dolly push-in, handheld) because motion is not a knob on this model |
| Transitions are shots too | a paper wipe or a flash wipe is generated, not composited |
| Budget | **8–16 min per chained shot** at 864×480 × 6.6 s on 4 steps; roughly a third of that on 2 steps |

Three finished films — nine shots each, **59.28 s** of output — took **71.8 / 84.9 /
95.5 min** to render. That ratio, about **80 minutes of compute per finished minute**,
is why long-form work is queue-driven and never interactive, and why the Story Wall
keeps its clips short, small and two-step (§4). The queue also carries the honest
failure mode of this box: when the node was down, the queue retried it every two minutes
for over an hour rather than pretending the render happened.

---

## 11. Measured end-to-end summary

| Metric | Value |
|---|---|
| Full turn: speech → picture → voice | **~17 s** |
| **Full turn with animation: speech → picture → voice → moving clip** | **117.5–124.3 s** (five turns) |
| **Animated clip: 864×480 × 5.17 s, 2 steps, warm** | **90.0 s** |
| Same clip at 4 steps | 204.2 s |
| Cold video node (~57.5 GiB of weights) | **~100–141 s**, absorbed by pre-warm |
| **Long-form: 9-shot finished film (59.28 s)** | **71.8–95.5 min** |
| LLM decode (35B MoE @ Q4_K_XL) | 61.65 tok/s |
| Image generation (1024×576, 8 steps) | 8.5 s |
| Speech synthesis real-time factor | 0.86–0.94 |
| GPU memory all-in (five models resident) | **84.7 GiB** of ~123 GiB aperture |
| RAM available at the worst measured moment | **14.9 GiB** of 122 GiB |
| RAM available with story mode released | **119 GiB** |
| Models resident simultaneously | **5** |
| Cumulative output on the reference machine | **~250 pictures, ~264 animated clips** |

## 12. Licence and redistribution

The documentation in this repository is released under the [MIT License](LICENSE).

This repository contains **only documentation**. No implementation code, prompts,
persona text, model weights, audio, or generated images are distributed here,
due to copyright and licence concerns: the language, speech, image and video models
are each bound by their own upstream licences and must be downloaded separately
from their official sources, and components of the image and video pipelines are
GPL-3.0. The video model used for animation is licensed for **private use** — which
is exactly the scope of this project, but is not a licence to redistribute it, and
its weights are not published here. If you are rebuilding a system like this, read
the licence terms of every model you download before re-hosting or redistributing
anything.
