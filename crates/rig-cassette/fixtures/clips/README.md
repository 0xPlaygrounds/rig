# Speech clips for the voice cells

Each `.wav` here is synthetic speech made from a text, and `clips.toml` admits it: its name, the text, its
length and the FNV-1a 64 checksum of the file. A voice cell sends a clip as the microphone, upsampled by a
whole factor, and the tape pins what was sent by its length and whether it is silence. No recording of a person
belongs here. All clips together stay under 262,144 bytes. `cassette_safety::every_clip_is_admitted_by_its_text`, which
runs with every feature set, checks that the folder holds only admitted clips, each with a text, its listed
length and sum, and this format. It cannot check that a clip was made by the recipe: a reviewer does.

## The recipe

```sh
clip() {  # clip NAME [VOICE] "TEXT"
  voice="${2:-en-us}"
  text="${3:-$2}"
  espeak-ng -v "$voice" -s 165 -w "$1.raw.wav" "$text"
  ffmpeg -loglevel error -y -i "$1.raw.wav" \
    -af "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse" \
    -ar 8000 -ac 1 -c:a pcm_s16le -bitexact -map_metadata -1 "$1.wav"
  rm "$1.raw.wav"
}
clip sea_story en-us "Please tell me a long story about the sea"
clip paris_weather en-us "What is the weather in Paris right now"
clip name_sam_rivera en-us "My name is Sam Rivera."
clip save_and_move_on en-us "Please save that and go to the next question."
clip long_story en-us "Tell me a long story about a lighthouse."
clip uh_huh en-us "Uh huh, uh huh."
clip spanish_hello es "Hola, quiero hablar en espanol."
clip whats_my_name en-us "What is my name?"
```

Made with eSpeak NG 1.52.0 and FFmpeg 9.0.2. Another version gives other bytes: update `bytes` and `sum` in
`clips.toml`, and record the cells that send the clip again if its length changed. One phrase with no pause in it
is one utterance to a provider's voice detection; a clip with a pause is heard as two.
