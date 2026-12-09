"""Put one executed AerialHandover program (scripts/run_handover_program.py) into a form to look at: the whole
task as one captioned video, a sheet of key frames and the timeline as text.

    python scripts/export_handover_run.py outputs/iris650_soarm100_uaquad600_AerialHandover_planning/ep2/qwen

Reads run.json, plan.json, run.mp4 and the skill_*.mp4 next to them; writes <run>/export/:
  task.mp4       the overview video with, under it, what each robot is doing (subtask, drone skill and site, arm
                 skill), and in the corner the acting robot's two camera views while a learned arm skill runs
  keyframes.png  the end of each manipulation step
  timeline.md    instruction, allocation, every subtask with its times and outcome, the result
Needs only the standard library and ffmpeg (with drawtext).
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("run", help="directory with run.json, plan.json, run.mp4")
p.add_argument("--scene", default=None, help="scene.json (default: the run directory's parent)")
p.add_argument("--restow-seconds", type=float, default=2.5, help="as the run's --restow-seconds (between the attempts of a retried skill)")
p.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
args = p.parse_args()

run = Path(args.run)
out = run / "export"
out.mkdir(exist_ok=True)
res = json.loads((run / "run.json").read_text())
plan = json.loads((run / "plan.json").read_text())
scene = json.loads(Path(args.scene or run.parent / "scene.json").read_text())
events = res["subtasks"]
LEARNED = {"pick", "take", "release", "drop"}
ROBOT_NAME = {r["name"]: r["preset"] for r in scene["robots"]}


def probe(path, entry):
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames" if entry == "nb_read_frames" else "-hide_banner",
                           "-show_entries", f"stream={entry}", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout.strip()


W, H = (int(v) for v in probe(run / "run.mp4", "width,height").split(","))
video_s = float(probe(run / "run.mp4", "duration"))
K = video_s / res["sim_time_s"]  # video seconds per simulated second


def esc(text):  # for a drawtext text= value
    return re.sub(r"([\\':%,\[\];=])", r"\\\1", text)


def draw(text, x, y, size=20, color="white", when=None):
    s = f"drawtext=fontfile={args.font}:text='{esc(text)}':x={x}:y={y}:fontsize={size}:fontcolor={color}"
    return s + (f":enable='between(t,{when[0] * K:.3f},{when[1] * K:.3f})'" if when else "")


BAR = 112
chain = [f"pad={W}:{H + BAR}:0:0:color=0x15171a",
         draw(f"Task: {scene['instruction']}", 16, H + 10, 19, "0xffd479"),
         draw(f"outcome: {'SUCCESS' if res['success'] else 'FAILED - ' + res['outcome']}", W - 330, H + 10, 19, "0x8fe388" if res["success"] else "0xff7b72"),
         f"drawtext=fontfile={args.font}:text='sim %{{eif\\:t/{K:.5f}\\:d}} s':x=16:y=14:fontsize=22:fontcolor=white:box=1:boxcolor=0x000000@0.5:boxborderw=6"]
for row, robot in enumerate(sorted(ROBOT_NAME)):
    y = H + 44 + 32 * row
    chain.append(draw(f"{robot} ({ROBOT_NAME[robot]})", 16, y, 19, "0x9ecbff"))
    mine = [e for e in events if e["robot"] == robot]
    t = 0.0
    for e in mine:
        if e["start"] > t + 0.05:
            chain.append(draw("waiting (hovering in place)", 330, y, 19, "0x8b949e", (t, e["start"])))
        arm = f"{e['arm']} [learned ACT policy]" if e["arm"] in LEARNED else e["arm"]
        chain.append(draw(f"{e['id']}  drone {e['drone']} @ {e['site']}   arm {arm}", 330, y, 19, "white", (e["start"], e["end"])))
        t = e["end"]
    if t < res["sim_time_s"]:
        chain.append(draw("finished (hovering in place)" if not res["not_run"] else "stopped", 330, y, 19, "0x8b949e", (t, res["sim_time_s"] + 1)))

# the acting robot's cameras while a learned skill runs (a retried skill: one clip per attempt)
inputs, overlays, last = ["-i", str(run / "run.mp4")], [], "base"
PW, PH = 512, 192
for e in events:
    if e["arm"] not in LEARNED:
        continue
    clips = sorted(run.glob(f"skill_{e['id']}_{e['arm']}_{e['robot']}_try*.mp4"), key=lambda f: int(re.search(r"try(\d+)", f.name).group(1)))
    t = e["start"]
    for n, clip in enumerate(clips):
        dur = int(probe(clip, "nb_frames")) / 25.0
        i = len(inputs) // 2
        inputs += ["-i", str(clip)]
        label = f"{e['robot']} cameras (wrist | base)  -  {e['arm']}" + (f", attempt {n + 1} of {len(clips)}" if len(clips) > 1 else "")
        overlays.append(f"[{i}:v]scale={PW}:{PH},pad={PW}:{PH + 30}:0:30:color=0x000000,{draw(label, 8, 6, 16)},setpts=PTS*{K:.5f}+{t * K:.3f}/TB[p{i}];"
                        f"[{last}][p{i}]overlay={W - PW - 12}:12:enable='between(t,{t * K:.3f},{(t + dur) * K:.3f})'[o{i}]")
        last = f"o{i}"
        t += dur + args.restow_seconds
graph = f"[0:v]{','.join(chain)}[base];" + ";".join(overlays) if overlays else f"[0:v]{','.join(chain)}[base]"
(out / "filter.txt").write_text(graph)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex_script", str(out / "filter.txt"), "-map", f"[{last}]",
                "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", str(out / "task.mp4")], check=True)
(out / "filter.txt").unlink()

# key frames: just before each manipulation step ends, and the end of the run
keys = [(e["end"] - 0.3, f"{e['id']} {e['robot']}: {e['arm']} done ({e['end']:.1f} s)") for e in events if e["arm"] in LEARNED]
keys += [(e["end"] - 0.1, f"{e['id']} {e['robot']}: at {e['site']} ({e['end']:.1f} s)") for e in events if e["drone"] == "goto" and e["site"] in ("exchange", "drop_base")]
keys.append((res["sim_time_s"] - 0.2, f"end ({res['sim_time_s']:.1f} s): {'hammer in the tote' if res['hammer']['in_tote'] else 'hammer NOT in the tote'}"))
keys.sort()
tiles = []
for n, (t, label) in enumerate(keys):
    f = out / f"_key{n}.png"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(t, 0) * K:.3f}", "-i", str(out / "task.mp4"), "-frames:v", "1",
                    "-vf", f"crop={W}:{H}:0:0,scale=640:-2,{draw(label, 10, 'h-30', 18)}:box=1:boxcolor=0x000000@0.6:boxborderw=5", str(f)], check=True)
    tiles.append(f)
cols = 3 if len(tiles) > 4 else 2
rows = -(-len(tiles) // cols)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-start_number", "0", "-i", str(out / "_key%d.png"), "-vf", f"tile={cols}x{rows}:padding=4",
                "-frames:v", "1", str(out / "keyframes.png")], check=True)
for f in tiles:
    f.unlink()

# the timeline as text
desc = {s["id"]: s.get("description", "") for s in plan.get("subtasks", [])}
md = [f"# {run.parent.name}: 完整任务过程", "",
      f"- 任务指令：{scene['instruction']}",
      f"- 规划：VLM（Qwen）根据场景图像与机器人能力描述生成 `plan.json`，编译为 `program.json`",
      f"- 执行：两架无人机各用训练得到的航点跟踪策略飞行；pick / take / release / drop 由对应的 ACT 机械臂策略（机载相机）完成",
      f"- 抓持方式：{res['grasp_model']}",
      f"- 结果：{'成功' if res['success'] else '失败（' + res['outcome'] + '）'}，仿真时长 {res['sim_time_s']} s", "",
      "## 任务分配", ""]
md += [f"- **{a['robot']}**（{ROBOT_NAME.get(a['robot'], '')}）：{a.get('role') or a.get('part', '')}。{a.get('reason', '')}" for a in plan.get("allocation", [])]
md += ["", "## 规划思路（VLM 原文）", "", plan.get("reasoning", ""), "", "## 子任务时间线", "",
       "| 开始 s | 结束 s | 子任务 | 机器人 | 无人机技能 @ 站位 | 机械臂技能 | 结果 | 跟踪误差 cm | 说明 |", "|---|---|---|---|---|---|---|---|---|"]
for e in sorted(events, key=lambda e: (e["start"], e["end"])):
    notes = "；".join(str(e[k]) for k in ("note", "note_grasp") if k in e)
    if e.get("tries"):
        notes = f"重试 {e['tries']} 次后" + ("；" + notes if notes else "")
    md.append(f"| {e['start']:.2f} | {e['end']:.2f} | {e['id']} | {e['robot']} | {e['drone']} @ {e['site']} | {e['arm']}{'（ACT）' if e['arm'] in LEARNED else ''} "
              f"| {e['result']} | {e['pos_err_cm']} | {desc.get(e['id'], '')}{' — ' + notes if notes else ''} |")
h = res["hammer"]
md += ["", "## 结果指标", "",
       f"- 锤子最终位置 {h['final_pos']}，在箱内：{'是' if h['in_tote'] else '否'}，静止：{'是' if h['at_rest'] else '否'}",
       f"- 锤子包围盒在箱体坐标系内：min {h['box_in_tote_frame']['min']}，max {h['box_in_tote_frame']['max']}",
       *[f"- {r} 跟踪误差：平均 {v['mean']} cm，最大 {v['max']} cm" for r, v in res["tracking_error_cm"].items()],
       f"- 两机最小间距 {res['min_drone_separation_m']} m",
       *([f"- 未执行的子任务：{', '.join(res['not_run'])}"] if res["not_run"] else []), "",
       "文件：`task.mp4`（带字幕的全程视频，右上角为学习技能执行时该机的腕部/机身相机画面）、`keyframes.png`（各操作步骤结束时的画面）。"]
(out / "timeline.md").write_text("\n".join(md) + "\n")
print(f"[export] {out}/task.mp4, keyframes.png, timeline.md")
