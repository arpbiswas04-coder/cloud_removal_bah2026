import os
import requests
import subprocess

token = "REMOVED"
username = "arpbiswas04-coder"
repo_name = "cloud_removal_bah2026"

# Create repo
resp = requests.post(
    "https://api.github.com/user/repos",
    headers={"Authorization": f"token {token}", "Accept": "application/vnd.github.v3+json"},
    json={"name": repo_name, "description": "BAH 2026 Upgrades for SpA-GAN"}
)
print("Create repo response:", resp.status_code)
if resp.status_code not in [201, 422]: # 422 means already exists
    print(resp.json())

# Git commands
cmds = [
    ["git", "config", "user.name", "arpbiswas04-coder"],
    ["git", "config", "user.email", "arpbiswas04-coder@users.noreply.github.com"],
    ["git", "add", "."],
    ["git", "commit", "-m", "BAH 2026 Upgrades: U-Net, PatchGAN, Cloud Head, FastAPI"],
    ["git", "branch", "-M", "main"],
    ["git", "remote", "add", "bah2026", f"https://{username}:{token}@github.com/{username}/{repo_name}.git"],
    ["git", "push", "-u", "bah2026", "main"]
]

for cmd in cmds:
    print("Running:", " ".join(cmd[:2]) + " ...")
    subprocess.run(cmd, check=False)
