#!/bin/bash
# finger.sh on the KWin of Fedora 44, with its keyboards too. Needs sudo and bubblewrap in a container that may mount,
# and a graphics card: without one that KWin paints nothing, and no window gets a frame.
set -u
R=/tmp/fed; mkdir -p $R /tmp/oci; W=$PWD
if [ -f target/fedora.tar.zst ]; then sudo tar -C $R --zstd -xpf target/fedora.tar.zst; else
  curl -sSfL https://dl.fedoraproject.org/pub/fedora/linux/releases/44/Container/x86_64/images/Fedora-Container-Base-Generic-44-1.7.x86_64.oci.tar.xz | tar -C /tmp/oci -xJ
  L=$(python3 - <<'P'
import json
b='/tmp/oci/'; o=lambda d: json.load(open(b+'blobs/'+d.replace(':','/')))
m=o(json.load(open(b+'index.json'))['manifests'][0]['digest'])
if 'manifests' in m: m=o(m['manifests'][0]['digest'])
print(*(b+'blobs/'+l['digest'].replace(':','/') for l in m['layers']))
P
)
  for l in $L; do sudo tar -C $R -xpf $l; done
  sudo cp --remove-destination /etc/resolv.conf $R/etc/resolv.conf
  sudo mount --bind /proc $R/proc; sudo mount --bind /dev $R/dev
  sudo chroot $R sh -c 'dnf -y -q --setopt=install_weak_deps=False install kwin maliit-keyboard plasma-keyboard plasma-wayland-protocols-devel wayland-protocols-devel wayland-devel python3-pip python3-devel gcc libffi-devel dbus-daemon glib2 gtk3 nss mesa-libgbm mesa-dri-drivers libglvnd-gles libglvnd-egl mesa-libEGL alsa-lib at-spi2-atk cups-libs libxkbcommon util-linux findutils procps-ng dejavu-sans-mono-fonts 2>&1 | tail -4; pip -q install pywayland 2>&1 | tail -1; useradd -u 1000 dev; setcap -r $(command -v kwin_wayland); rpm -q kwin plasma-keyboard maliit-keyboard'
  sudo umount $R/proc $R/dev
  sudo tar -C $R --zstd -cpf - . > target/fedora.tar.zst
fi
sudo mkdir -p $R/work; ls $R/usr/bin | grep -i "maliit\|plasma-keyboard\|kwin_wayland"
fed() { sudo bwrap --bind $R / --dev-bind /dev /dev --proc /proc --ro-bind /sys /sys --perms 1777 --tmpfs /tmp --bind /work /work --chdir $W --cap-add CAP_SETUID --cap-add CAP_SETGID --setenv HOME /home/dev setpriv --reuid 1000 --regid 1000 --groups $(stat -c %g /dev/dri/renderD128) bash -c "$1"; }
fed 'kwin_wayland --version; id -u'
B=$W/target/cefinspect/release/rig-window-cef
for k in own plasma-keyboard maliit-keyboard; do
  echo "===== KWin 6, $k"
  fed "export KWIN_COMPOSE=O2 NAME=six${BEFORE:-}-$k; [ $k = own ] || export KEYBOARD=\$(command -v $k); bash window/demo/finger.sh $B"
done
