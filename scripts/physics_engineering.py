"""Explicitly scripted engineering validation; never a GPT benchmark."""

from pathlib import Path
import json
import time
from PIL import Image
from openocto.worlds.lab001 import LabWorld, TRAYS


def main():
    out = Path("artifacts/engineering-physics")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with LabWorld() as world:
        Image.fromarray(world.render()).save(out / "initial.png")
        log = []
        for i in range(2):
            body = world.model.body(f"sample_{i}").id
            p = world.data.xpos[body].copy()
            p[2] += 0.0375
            for op, xyz in [("pick", p), ("place", [*TRAYS[i], 0.016])]:
                actions = world.plan_skill(op, xyz)
                for j, action in enumerate(actions):
                    world.step(action)
                    if j % 200 == 0:
                        print(
                            op,
                            i,
                            j,
                            world.data.site_xpos[world._site],
                            world.data.xpos[body],
                            world.skill_result(op),
                            flush=True,
                        )
                result = world.skill_result(op)
                log.append({"op": op, "sample_index": i, "result": result})
                Image.fromarray(world.render()).save(out / f"{i}-{op}.png")
                print(json.dumps(log[-1]), flush=True)
        for action in world.plan_skill("finish"):
            world.step(action)
        result = {
            "kind": "engineering-scripted-not-GPT",
            "seconds": time.perf_counter() - started,
            "evaluation": world.evaluate(),
            "actions": log,
        }
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
