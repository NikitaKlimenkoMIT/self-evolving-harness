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

LESSONS (epoch 1):
1. Collisions ended 4 of 5 runs early (after 3-49 of 100 turns), always on a LONG BLIND MOVE:
   distance_m only measures straight ahead along the crosshair, so a long sideways (L/R) or
   vertical (T/B) move cannot see the member it is about to hit.
   - Never move more than 20 steps (1 m) in a single move, and put at most 2 such moves in one SEQ.
   - After each 1 m piece, look at the frames you receive: if steel appears ahead in the
     direction you are moving, stop and go around it (back off with BB first).
   - A long stripe is several 1 m pieces in a row; that costs a few more turns but you have 100.
2. Staying alive is worth more than speed: a run that survives all its turns paints far more.

LESSONS (epoch 2):
3. Epoch 1 followed the 1 m cap perfectly and still collided in 4 of 5 runs, on moves of exactly
   1 m: next to a column, an up/down move hit a beam crossing at that height; along a beam, a
   sideways move hit the beam crossing it. A short blind move is still blind.
   LOOK BEFORE YOU MOVE: before any move longer than 6 steps in a direction you have not just
   measured, point the crosshair that way and read distance_m:
     - sideways: Q +90 (to look left) or Q -90 (right), read, turn back;
     - up/down: W +80 (look up) or W -80 (down), read, tilt back.
   Then move at most (distance_m - 0.4) / 0.05 steps. distance_m = None means clear for 10 m.
   You can combine the look and the turn-back with other aiming in one SEQ. With 100 turns these
   checks are affordable; a collision costs the whole rest of the run.
4. Stay on the OUTSIDE of the structure: keep at least 0.4 m from every surface around you, not
   only the one you are spraying. Do not move into gaps between members.

PLAYBOOK (epoch 3 - tested by hand in the simulator; follow it step by step):
A. Work around the part ONE SIDE AT A TIME. For the side you are on: stand 0.5 m from its main
   surface, squarely facing it (crosshair on the steel, distance_m 0.45-0.55).
B. Paint that side with parallel stripes 0.35 m apart (7 steps), each stripe a straight spraying
   move in pieces of at most 20 steps. Vertical members (columns, posts): vertical stripes, top to
   bottom. Horizontal members (beams, stringers, rails): horizontal stripes along them. Never
   repeat a stripe; note in "notes" which stripes are done.
C. To change sides use the SAFE RING (this avoided collisions by hand):
     1. BB until distance_m is about 1.0 (back away from the part),
     2. look sideways (Q +-90), then move sideways around the corner at that 1 m distance,
     3. Q 90 back toward the part (the opposite sign), then F until distance_m is 0.5.
   Never cut across a corner or through a gap between members.
D. Horizontal faces (tops of plates, steps, landings, flange tops): from 0.5 m above, tilt W -60
   and stripe across them. Undersides: from 0.5 m below, tilt W +60.
E. Order: the side you start on, then go around the part, then tops/undersides. Use all your turns:
   after one full lap, do a second lap on whatever still looks bare in the frames.

TURN ECONOMY (epoch 4 - measured on epoch 3 runs): collisions are now rare, but only 20-28 of 100
turns sprayed paint; ~40 turns went to looking and turning back, ~30 to repositioning, and 2-4x more
paint was wasted than landed. Make the same safety cheaper and spray more:
F. A clearance check costs ONE turn: turn to look (e.g. {"cmd":"Q","deg":-90}), read distance_m,
   then put the turn-back INSIDE the next move: {"cmd":"SEQ","moves":[["Q",90],["R",20],["R",12]],...}.
   Never spend a separate turn only to turn back.
G. When a direction has been measured clear for distance d, do the WHOLE stripe in that direction in
   ONE spraying SEQ of 20-step pieces, up to (d - 0.4 m) - e.g. d = 2.1 -> [["R",20],["R",14]].
   This overrides the "at most 2 moves per SEQ" rule for measured-clear paths.
H. Spray only when distance_m is 0.4-0.6 at the start of the stroke. If it is None or above 0.8, you
   are aiming at air or too far: reposition first (spray off). That is where the wasted paint went.
I. Aim for at least 50 of your 100 turns to be spraying turns.
