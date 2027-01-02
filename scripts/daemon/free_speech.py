"""Cuts turns of free speech out of the AMI meetings (CC BY 4.0), for measure_the_pauses.

free_speech.py AMI CLIPS: AMI holds annotations.zip and MEETING.N.wav. A turn has 3 s without a word
of that person on both sides and ends with a sentence. Others may speak meanwhile, so where the
person is silent for 0.1 s or more there is faint noise in place of the recording: the pauses are
theirs, the quiet in them is not. Of each person the first 6 turns with a pause of 0.5 s or more
inside a sentence are taken, and the first 2 without. Beside each clip, a .words file has for each word its start and end in ms and whether a sentence ends there."""
import array, random, statistics, sys, wave, zipfile
import xml.etree.ElementTree as xml
from pathlib import Path

ami, clips = map(Path, sys.argv[1:])
notes = zipfile.ZipFile(ami / 'annotations.zip')
channels = {(m.get('observation'), s.get('nxt_agent')): s.get('channel')
            for m in xml.fromstring(notes.read('corpusResources/meetings.xml')).iter('meeting')
            for s in m.iter('speaker')}


def words(meeting, agent):
    said = []
    for w in xml.fromstring(notes.read(f'words/{meeting}.{agent}.words.xml')).iter('w'):
        if w.get('punc') == 'true':
            if said and (w.text or '').strip() in ('.', '?', '!'):
                said[-1][2] = 1
        elif w.get('starttime') and w.get('endtime'):
            said.append([float(w.get('starttime')), float(w.get('endtime')), 0, w.text or ''])
    return said


clips.mkdir(parents=True)
kept, gaps = [], []
for meeting in sorted({p.name.split('.')[0] for p in ami.glob('*.*.wav')}):
    everyone = {agent: words(meeting, agent) for agent in 'ABCD'}
    for agent, said in everyone.items():
        turns, mine = [], 0
        for word in said:
            if turns and word[0] - turns[-1][-1][1] < 3:
                turns[-1].append(word)
            else:
                turns.append([word])
        room = {True: 6, False: 2}
        for turn in turns:
            begin, end = turn[0][0], turn[-1][1]
            pauses = any(b[0] - a[1] >= .5 and not a[2] for a, b in zip(turn, turn[1:]))
            if not 4 <= end - begin <= 25 or not turn[-1][2] or not room[pauses]:
                continue
            room[pauses] -= 1
            with wave.open(str(ami / f'{meeting}.{channels[meeting, agent]}.wav')) as sound:
                rate = sound.getframerate()
                assert (rate, sound.getnchannels(), sound.getsampwidth()) == (16_000, 1, 2)
                start = max(0, begin - .1)
                sound.setpos(int(start * rate))
                data = array.array('h', sound.readframes(int((end + .15 - start) * rate)))
            for a, b in zip(turn, turn[1:]):
                if b[0] - a[1] >= .1:
                    # Words are marked to a few hundredths of a second.
                    for at in range(int((a[1] + .03 - start) * rate), int((b[0] - .03 - start) * rate)):
                        data[at] = random.Random(at).randint(-3, 3)
            name = clips / f'{meeting}-{agent}-{mine}'
            with wave.open(f'{name}.wav', 'wb') as out:
                out.setparams((1, 2, rate, 0, 'NONE', ''))
                out.writeframes(data.tobytes())
            Path(f'{name}.words').write_text(''.join(
                f'{(a - start) * 1000:.0f} {(b - start) * 1000:.0f} {whole} {text}\n' for a, b, whole, text in turn))
            gaps += [b[0] - a[1] for a, b in zip(turn, turn[1:]) if not a[2]]
            kept.append(end - begin)
            mine += 1
        print('turns', meeting, agent, mine)
print(f'recordings {len(kept)}, {statistics.median(kept):.1f} s (median); pauses inside a sentence:',
      ', '.join(f'{sum(g >= least for g in gaps)} of {least} s or more' for least in (.24, .88, 1.4, 2)))
