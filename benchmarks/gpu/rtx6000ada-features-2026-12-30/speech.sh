# the transcription routes with one speech in each format: a small random Muse Spark stands for the model, so the text means nothing
cd ~/st; export DO_NOT_TRACK=1; E=~/st/t-rt/release/glyd-engine; mkdir -p speech f5/sp; cd speech
[ -s a.wav ] || curl -sL -A "generic-client/1.0" -o a.wav https://upload.wikimedia.org/wikipedia/commons/b/bb/Neil_Armstrong_small_step.wav; ls -l a.wav; ffprobe -hide_banner a.wav 2>&1 | tail -2
f() { ffmpeg -v error -y -i a.wav "$@" || echo "ffmpeg failed: $*"; }
f -ar 16000 w16.wav; f -c:a pcm_s24le -ar 48000 -ac 2 w24.wav; f -c:a pcm_f32le wf.wav; f -ar 44100 x.flac; f -ar 44100 -b:a 96k x.mp3; f -ar 44100 -c:a libvorbis v.ogg; f -c:a libopus -ar 48000 o.ogg; f -c:a libopus -ar 48000 -ac 2 o2.opus; f -c:a aac -ar 44100 x.m4a; f -c:a aac -ar 44100 x.aac; f -c:a libopus -ar 48000 x.webm; f -c:a alac x-alac.m4a; f -ar 48000 -ac 6 six.wav; ffmpeg -v error -y -stream_loop 2 -i a.wav -ar 16000 long.wav; cp x.flac wrongname.mp3; head -c 20000 x.mp3 > cut.mp3; printf 'not audio at all' > no.wav; cd ..
rm -rf tiny-muse; $E logitsmodel muse ~/st/tiny-muse --servable > f5/sp/made.txt 2>&1; echo "model rc $?"; tail -1 f5/sp/made.txt | cut -c1-300
$E serve ~/st/tiny-muse --port 8000 --users 4 > f5/sp/serve.txt 2>&1 & p=$!; for i in $(seq 1 60); do curl -sf -m 3 http://127.0.0.1:8000/v1/models >/dev/null && break; kill -0 $p 2>/dev/null || { tail -4 f5/sp/serve.txt; exit; }; sleep 1; done
T=http://127.0.0.1:8000/v1/audio/transcriptions
for x in w16.wav w24.wav wf.wav x.flac x.mp3 v.ogg o.ogg o2.opus x.m4a x.aac wrongname.mp3 six.wav x.webm x-alac.m4a cut.mp3 no.wav; do echo "$x $(curl -s -m 100 -w ' %{http_code}' $T -F file=@speech/$x -F model=m | cut -c1-260)"; done
echo "-- longer than a piece"; curl -s $T -F file=@speech/long.wav -F model=m -F response_format=verbose_json | python3 -I -c "import json,sys; d=json.load(sys.stdin); print(d.get('duration'),[(s['start'],s['end'],len(s['text'])) for s in d.get('segments',[])],{k:v for k,v in d.items() if k not in('text','segments')})"
echo "-- text"; curl -s -w ' %{http_code} %{content_type}' $T -F file=@speech/x.mp3 -F model=m -F response_format=text -F language=en | tail -c 160; echo
echo "-- srt"; curl -s -w ' %{http_code}' $T -F file=@speech/x.mp3 -F model=m -F response_format=srt | cut -c1-300; echo
echo "-- stream"; curl -sN $T -F file=@speech/x.mp3 -F model=m -F stream=true | grep -o '"type":"[a-z.]*"' | sort | uniq -c
echo "-- translations"; curl -s -w ' %{http_code}' http://127.0.0.1:8000/v1/audio/translations -F file=@speech/x.mp3 -F model=m | tail -c 100; echo
kill -TERM $p; wait $p; echo "serve rc $?"; echo SPDONE
