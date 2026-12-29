"""Check partial panel reports against each proved boundary."""

from tempfile import TemporaryDirectory
from pathlib import Path
from decide import freeze, decision
from replay import RULES
from frontier import reject


def run():
    tests = 0
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        p = folder / "plan.csv"
        y = folder / "responses.csv"
        y.write_text("group\nA\nB\nA\n")
        freeze(y, p, "C")
        try:
            freeze(y, p, "M")
        except FileExistsError:
            pass
        else:
            raise AssertionError("overwrote a plan")
        for rule in ["C", "M", "M-batched"]:
            r = RULES["composition" if rule == "C" else "maximin"]
            for stage, t in enumerate([10, 15]):
                # At the late look, arrive with four singleton groups at half whenever possible.
                for d in range(9):
                    for s in range(17 - 2 * d):
                        hits = [1] * s + [2] * d + [0] * (20 - s - d)
                        prefix = s + d if not stage else min(4, s + d)
                        p.write_text(
                            "group,size,tag,rule\n"
                            + "".join(
                                f"{i},2,{10 if i < prefix else t},{rule}\n"
                                for i in range(20)
                            )
                        )
                        y.write_text(
                            "group,measured,hits\n"
                            + "".join(f"{i},2,{h}\n" for i, h in enumerate(hits))
                        )
                        z = decision(p, y, t)
                        a = min(prefix, s)
                        b = prefix - a
                        early = reject(r[0], a, b)
                        expected = (
                            "early_rejection"
                            if early or (stage and reject(r[1], s, d))
                            else "feasible"
                            if s + 2 * d >= 15
                            else "continue"
                        )
                        assert z["action"] == expected
                        tests += 1
            y.write_text("group,measured,hits\n")
            try:
                decision(p, y, 20)
            except ValueError:
                pass
            else:
                raise AssertionError("missing batch was accepted")
    print("Decision cases checked:", tests)


if __name__ == "__main__":
    run()
