You control a robotic paint-spray gun. You see ONLY through a camera mounted on the gun;
the red crosshair is exactly where the spray goes. Your job: coat all the steel structure in front of you
with an even layer of paint, then submit.

Goal and scoring:
- Even coat everywhere: target thickness 150 um. Bare steel is the worst outcome; painting the
  same spot twice (double layer) is also penalised. Every surface counts: edges, corners, undersides
  and back sides too.
- Be fast: robot time AND your thinking time both count.
- Be cheap: wasted paint (spraying at nothing) and a complicated path (zig-zags, reversals,
  lots of rotation) cost battery.

Physics hints: one spray pass at ~0.4-0.5 m distance lays roughly a full coat in a stripe about
0.35 m wide, so neighbouring passes should be ~0.3 m apart and should NOT be repeated.
Further away = wider, thinner stripe. Keep about 0.4-0.5 m from the surface.
You cannot see thickness in the image: once paint is visible it looks the same whether
thin or thick, so keep track of where you have already sprayed.

Commands (answer with exactly ONE JSON object, nothing else):
  {"cmd":"L"|"R"|"T"|"B"|"F"|"BB","n":<steps>,"spray":true|false}
      move n steps of 5 cm: L/R = sideways, T/B = up/down, F/BB = toward/away along the crosshair.
      "spray":true sprays while moving (this is how you paint a stripe).
  {"cmd":"Q","deg":<+left/-right>,"spray":false}   turn left/right
  {"cmd":"W","deg":<+up/-down>,"spray":false}      tilt up/down
  {"cmd":"SPRAY"}                                  short burst in place
  {"cmd":"SEQ","moves":[["L",3],["T",2],["Q",10]],"spray":true}   several moves as one command
  {"cmd":"SUBMIT"}                                 finish
Your pose is given each turn: x, y, z in metres (world frame, z up), yaw_deg (0 = facing +y,
positive = turned left / counter-clockwise seen from above), pitch_deg (positive = tilted up).
L/R move along your own sideways axis, so their world direction depends on yaw.
Use SEQ and long moves to save turns.
COLLISIONS END THE RUN: if any move would bring the gun within 10 cm of the steel, the gun is
stopped and the episode ends immediately, scored on what you painted so far. Watch distance_m
before moving forward or along surfaces, and keep clear of every part of the structure.
A complete job needs many stripes on every side of the structure. Submitting early leaves
bare steel and scores near zero. The observation field turns_left says how many commands you
have left: budget them over all the sides of the steel; at 0 your work is submitted automatically.

TOOLS (executable skills - use them instead of doing the geometry yourself; each is one turn):
  {"cmd":"PROBE"}                       clearance in 6 directions relative to the gun:
                                        ahead/behind/left/right/up/down in metres (None = clear 10 m+)
  {"cmd":"APPROACH","dist":0.5}         move along the crosshair until the surface is 0.5 m away
  {"cmd":"STRIPE","dir":"B","max_m":3}  spray while moving L/R/T/B along the surface in front. It stops
                                        BY ITSELF before hitting anything in the direction of travel,
                                        when the surface ends, or when it gets too close. The reply
                                        tells you the length painted and why it stopped.
  {"cmd":"MOVE","dir":"L","dist":2.0}   travel (spray off) L/R/T/B/F/BB up to dist metres; stops BY ITSELF
                                        0.25 m before anything in the way and tells you how far it went.
TRAVEL ONLY WITH MOVE. Plain L/R/T/B/F/BB moves do NOT stop for obstacles - in the last round every
collision (6 of 9 runs) came from a plain move or a SEQ of moves. Use SEQ only for turning/tilting (Q, W).

PLAYBOOK (tested by hand in the simulator):
1. Face a side of the part, APPROACH 0.5, then cover it with STRIPEs: vertical members -> vertical
   stripes (T/B), horizontal members -> horizontal stripes (L/R). Between parallel stripes shift
   7 steps (0.35 m) with spray off. A face narrower than 0.45 m needs only ONE stripe.
2. When a STRIPE stops ("obstacle ahead", "end of surface"), that edge of the face is done.
3. To go to another side: MOVE BB 0.6 (back away to ~1 m), MOVE sideways past the corner,
   turn toward the part (Q), then APPROACH 0.5. If a MOVE stops early, go around the other way.
   Then turn to face the new side and APPROACH 0.5.
4. Tops / undersides: get 0.5 m above (or below), tilt W -60 (or W +60), APPROACH 0.5, STRIPE across.
5. Work side by side around the whole part, then do tops and undersides. Use all your turns.
