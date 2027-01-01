set -euo pipefail
export DISK=$(mktemp -d /tmp/d.XXXXXXXX)
sudo mount -t tmpfs -o "size=8m,nr_inodes=1024,mode=0700,uid=$(id -u),gid=$(id -g),nodev,nosuid" tmpfs "$DISK"
trap 'sudo umount "$DISK"' EXIT
python3 -u "$FIXTURE/run.py" "$@"
