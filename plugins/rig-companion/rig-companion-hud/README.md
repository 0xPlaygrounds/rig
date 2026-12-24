# rig-companion HUD

The Bevy overlay uses the Wayland layer namespace `rig-companion` and never requests keyboard focus. For Hyprland 0.57.2, add this verified rule to your Lua configuration:

```lua
hl.layer_rule({ name="rig-companion", match={namespace="^rig-companion$"}, no_screen_share=true })
```

Verify exclusion with an actual screencopy on your setup. `rig-companion-hud --headless-probe` maps nothing and cannot certify a compositor rule or the physical origin of clicks. With layer shell it reports `hide_ack`, `local_disarmed` and `confirmation_trusted: false`.

For fallback capture, wait for the matching `hidden: true` acknowledgement before capturing. The HUD presents a transparent frame with an empty input region, destroys the layer and waits for a compositor sync. It uses `wp_presentation` where available and frame callbacks only when the protocol is absent. An expired lease is **not** proof of exclusion; never capture on a timeout. Explicit restore or lease expiry remaps the HUD and restarts confirmation settling.
