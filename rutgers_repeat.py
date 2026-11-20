"""Upload and run the fixed Rutgers repeat experiment with one interactive SSH login."""
import argparse
import getpass
import json
from pathlib import Path
import shlex
import time
import traceback

import paramiko

ROOT = Path(__file__).resolve().parent
REMOTE = "/common/users/aks291/after-the-flood"
OUTPUT = ROOT / "work/repeats"
STATUS = OUTPUT / "status.json"


def status(value):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(json.dumps(value), flush=True)


def command(client, text):
    _, stdout, stderr = client.exec_command(text, timeout=30)
    output = stdout.read().decode()
    error = stderr.read().decode()
    if stdout.channel.recv_exit_status():
        raise RuntimeError(output + error)
    return output.strip()


def run(stage):
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home() / ".ssh/known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        password = getpass.getpass("Rutgers password (input hidden): ")
        client.connect("ilab1.cs.rutgers.edu", username="aks291", password=password,
                       allow_agent=False, look_for_keys=False, timeout=30,
                       auth_timeout=90)
        del password
        client.get_transport().set_keepalive(30)
        sftp = client.open_sftp()
        settings = {
            "repeat": ("repeat_ilab.sbatch", "repeats", "repeat", 5),
            "expanded": ("expanded_ilab.sbatch", "expanded", "expanded", 1),
            "expanded-repeat": ("repeat_floodnet_ilab.sbatch", "expanded_repeats", "floodnet-repeat", 2),
        }
        job_script, directory, prefix, expected = settings[stage]
        upload = [job_script]
        if stage != "expanded-repeat":
            upload.append("finetune.py")
        if stage == "expanded":
            upload.append("prepare_floodnet.py")
        for name in upload:
            sftp.put(str(ROOT / name), REMOTE + "/" + name)
        job = command(client, f"cd {shlex.quote(REMOTE)} && sbatch --parsable {job_script}").split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected Slurm job identifier {job}")
        status({"job": job, "state": "SUBMITTED"})
        seen_log = 0
        while True:
            state = command(client, f"sacct -j {job} -X -n -o State,ExitCode").strip()
            status({"job": job, "state": state})
            try:
                live_path = OUTPUT / f"{prefix}-{job}-live.log"
                sftp.get(f"{REMOTE}/logs/{prefix}-{job}.log", str(live_path))
                live = live_path.read_text(encoding="utf-8", errors="replace")
                if len(live) > seen_log:
                    print(live[seen_log:], end="", flush=True)
                    seen_log = len(live)
            except FileNotFoundError:
                pass
            if any(word in state for word in ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")):
                log = command(client, f"tail -n 30 {REMOTE}/logs/{prefix}-{job}.log")
                raise RuntimeError(state + "\n" + log)
            if "COMPLETED" in state:
                break
            time.sleep(20)
        remote_paths = command(client, f"find {REMOTE}/work/{directory} -maxdepth 1 -type d -name '{job}-*'").splitlines()
        if len(remote_paths) != expected:
            raise RuntimeError(f"Expected {expected} training outputs, found {len(remote_paths)}")
        for remote in remote_paths:
            local = OUTPUT / Path(remote).name
            local.mkdir(exist_ok=True)
            for name in ("config.json", "history.json", "validation_predictions.csv", "best.pt"):
                sftp.get(remote + "/" + name, str(local / name))
        sftp.get(f"{REMOTE}/logs/{prefix}-{job}.log", str(OUTPUT / f"{prefix}-{job}.log"))
        if stage in {"expanded", "expanded-repeat"}:
            sftp.get(f"{REMOTE}/data/FloodNet/provenance.json", str(OUTPUT / "FloodNet-provenance.json"))
            for remote in remote_paths:
                sftp.get(remote + "/auxiliary.json", str(OUTPUT / Path(remote).name / "auxiliary.json"))
        if stage == "expanded-repeat":
            sftp.get(REMOTE + "/finetune.py", str(OUTPUT / "remote-finetune.py"))
        status({"job": job, "state": "DOWNLOADED", "runs": [Path(p).name for p in remote_paths]})
        print("RUNS COMPLETE AND DOWNLOADED", flush=True)
    except BaseException as error:
        status({"state": "ERROR", "error": str(error)})
        traceback.print_exc()
    finally:
        client.close()
    input("Press Enter to close.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("repeat", "expanded", "expanded-repeat"), default="repeat")
    args = parser.parse_args()
    OUTPUT = ROOT / "work" / {"repeat": "repeats", "expanded": "expanded",
                               "expanded-repeat": "expanded_repeats"}[args.stage]
    STATUS = OUTPUT / "status.json"
    run(args.stage)
