import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def replace(filedata, token, value):
    return filedata.replace(token, value)


def perform_train(
    project_name,
    partition,
    repo_dir,
    root_dir,
    gpu_type="A100",
    lr=5e-4,
    is_reversed=False,
):
    list_cmd = []

    betas = [0.1, 1.0, 5.0]
    latents = [6, 12, 20]
    losses = ["focal_tversky", "dice_ce"]

    for beta in betas:
        for latent in latents:
            for loss in losses:
                with open("scripts/jobs_template/_template_train.sh", "r") as f:
                    filedata = f.read()

                filedata = replace(filedata, "<project_name>", str(project_name))
                filedata = replace(filedata, "<partition>", str(partition))
                filedata = replace(filedata, "<gpu_type>", str(gpu_type))
                filedata = replace(filedata, "<repo_dir>", str(repo_dir))
                filedata = replace(filedata, "<root_dir>", str(root_dir))
                filedata = replace(filedata, "<lr>", str(lr))
                filedata = replace(filedata, "<beta>", str(beta))
                filedata = replace(filedata, "<latent>", str(latent))
                filedata = replace(filedata, "<loss>", str(loss))

                p = project_name.replace("-", "_")
                exp_name = f"lr{lr}_beta{beta}_latent{latent}_{loss}"
                filename = f"scripts/jobs/{exp_name}_{p}.sh"

                with open(filename, "w") as f:
                    f.write(filedata)

                list_cmd.append(f"sbatch {filename}")

    if is_reversed:
        list_cmd = list(reversed(list_cmd))

    txt = "\n".join(list_cmd) + "\n"

    os.makedirs("scripts/bash", exist_ok=True)
    with open("scripts/bash/readme.txt", "w") as f:
        f.write(txt)

    print(txt)


def main():
    # Fill in before running on HPC
    perform_train(
        project_name="<NAISS-project-id>",   # e.g. NAISS2025-5-504
        partition="<partition>",               # e.g. alvis, gpu, a100
        repo_dir="<path/to/repo/on/hpc>",     # e.g. /mimer/NOBACKUP/groups/.../deal241-uncertainty
        root_dir="<path/to/LundProbe/lund-probe>",
        gpu_type="A100",                       # A100, A40, V100, ...
    )


if __name__ == "__main__":
    main()
