# Regenerates the MPEG-TS demuxer oracle fixtures in this directory.
#
# Requires FFmpeg 9.1 on PATH (the reference used: gyan.dev 9.1-full_build).
#
# For every transport stream two expectation files are written:
#   <base>.streams.txt  - stream fields as the C demuxer sets them:
#       index|codec_name|codec_type|id|time_base|codec_tag_string|language|dispositions
#     Taken from `ffprobe -analyzeduration 0 -probesize 32 -show_streams -of json`
#     so that no parser/decoder runs: codec ids are exactly the mpegts.c ones
#     (e.g. stream type 0x03/0x04 -> "mp3", only the mpegaudio parser turns it
#     into "mp2" later). `dispositions` is the alphabetically sorted list of
#     non-zero AV_DISPOSITION_* names.
#   <base>.packets.txt  - every packet after the parser stage:
#       stream|pts|dts|size|pos|flags|md5
#     Taken from `ffprobe -show_packets -show_data_hash md5 -show_entries
#     packet=stream_index,pts,dts,size,pos,flags,data_hash -of json`.
#     Missing timestamps/positions are written as "N/A".
#
# Usage: pwsh -File generate.ps1

$ErrorActionPreference = 'Stop'
$ffmpeg = 'ffmpeg'
$ffprobe = 'ffprobe'

$v = @('-f', 'lavfi', '-i', 'testsrc2=size=64x48:rate=25')
$a = @('-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000')
$a2 = @('-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=44100')
$t = @('-t', '0.2')
$zero = @('-muxdelay', '0', '-muxpreload', '0')

function Encode([string[]]$cmd) {
    & $ffmpeg -hide_banner -loglevel error -y @cmd
}

# --- fixture matrix ---------------------------------------------------------
Encode ($v + $a + $t + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-metadata:s:a:0', 'language=eng') + $zero + @('-f', 'mpegts', 'mpeg2_mp2.ts'))
Encode ($v + $a + $t + @('-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac') + $zero + @('-f', 'mpegts', 'h264_aac.ts'))
Encode ($v + $t + @('-c:v', 'libx265', '-preset', 'ultrafast', '-x265-params', 'log-level=none') + $zero + @('-f', 'mpegts', 'hevc_only.ts'))
Encode ($a + $t + @('-c:a', 'ac3') + $zero + @('-f', 'mpegts', 'ac3_only.ts'))
Encode ($v + $a + $a2 + $t + @('-map', '0:v', '-map', '1:a', '-map', '2:a', '-c:v', 'mpeg2video', '-c:a:0', 'mp2', '-c:a:1', 'ac3') + $zero + @('-f', 'mpegts', 'multi_stream.ts'))
Encode ($v + $a + $t + @('-c:v', 'mpeg2video', '-c:a', 'ac3') + $zero + @('-f', 'mpegts', 'mpeg2_ac3.m2ts'))
# More frequent PCRs so the mpegtsraw demuxer can estimate the bitrate.
# (mpegts_read_header's raw path starts scanning after the 8 KiB probe read.)
Encode ($v + $a + @('-t', '0.5') + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-pcr_period', '20') + $zero + @('-f', 'mpegts', 'raw_pcr.ts'))

# --- expectations -----------------------------------------------------------
function Field([object]$v, [string]$name) {
    if ($null -eq $v) { return 'N/A' }
    $s = [string]$v
    if ($s -eq '' -or $s -eq 'N/A') { return 'N/A' }
    $s
}

Get-ChildItem *.ts, *.m2ts | ForEach-Object {
    $base = $_.BaseName

    $streams = & $ffprobe -hide_banner -loglevel error -analyzeduration 0 -probesize 32 -show_streams -of json $_.Name | ConvertFrom-Json
    $lines = foreach ($s in $streams.streams) {
        $disp = @()
        if ($s.disposition) {
            $disp = @($s.disposition.PSObject.Properties | Where-Object { $_.Value -ne 0 } | ForEach-Object { $_.Name } | Sort-Object)
        }
        $lang = ''
        if ($s.tags -and $s.tags.language) { $lang = $s.tags.language }
        '{0}|{1}|{2}|{3}|{4}|{5}|{6}|{7}' -f $s.index, $s.codec_name, $s.codec_type, $s.id, $s.time_base, $s.codec_tag_string, $lang, ($disp -join ',')
    }
    Set-Content -Path "$base.streams.txt" -Value $lines -Encoding ascii

    $progs = & $ffprobe -hide_banner -loglevel error -analyzeduration 0 -probesize 32 -show_programs -of json $_.Name | ConvertFrom-Json
    $plines = foreach ($pr in $progs.programs) {
        $sn = ''; $sp = ''
        if ($pr.tags) {
            if ($pr.tags.service_name) { $sn = $pr.tags.service_name }
            if ($pr.tags.service_provider) { $sp = $pr.tags.service_provider }
        }
        $idxs = @($pr.streams | ForEach-Object { $_.index }) -join ','
        '{0}|{1}|{2}|{3}|{4}|{5}' -f $pr.program_id, $pr.pmt_pid, $pr.pcr_pid, $sn, $sp, $idxs
    }
    Set-Content -Path "$base.programs.txt" -Value $plines -Encoding ascii

    $packets = & $ffprobe -hide_banner -loglevel error -show_packets -show_data_hash md5 -show_entries 'packet=stream_index,pts,dts,size,pos,flags,data_hash' -of json $_.Name | ConvertFrom-Json
    $plines = foreach ($p in $packets.packets) {
        $md5 = ''
        if ($p.data_hash) { $md5 = $p.data_hash -replace '^MD5:', '' }
        '{0}|{1}|{2}|{3}|{4}|{5}|{6}' -f (Field $p.stream_index 'stream_index'), (Field $p.pts 'pts'), (Field $p.dts 'dts'), (Field $p.size 'size'), (Field $p.pos 'pos'), (Field $p.flags 'flags'), $md5
    }
    Set-Content -Path "$base.packets.txt" -Value $plines -Encoding ascii
}

# --- mpegtsraw demuxer expectation (compute_pcr) ----------------------------
# pts|dts|duration|size|pos|flags|md5 for every TS packet of raw_pcr.ts.
$raw = & $ffprobe -hide_banner -loglevel error -f mpegtsraw -compute_pcr 1 -show_packets -show_data_hash md5 -show_entries 'packet=pts,dts,duration,size,pos,flags,data_hash' -of json 'raw_pcr.ts' | ConvertFrom-Json
$rlines = foreach ($p in $raw.packets) {
    $md5 = ''
    if ($p.data_hash) { $md5 = $p.data_hash -replace '^MD5:', '' }
    '{0}|{1}|{2}|{3}|{4}|{5}|{6}' -f (Field $p.pts 'pts'), (Field $p.dts 'dts'), (Field $p.duration 'duration'), (Field $p.size 'size'), (Field $p.pos 'pos'), (Field $p.flags 'flags'), $md5
}
Set-Content -Path 'raw_pcr.raw.txt' -Value $rlines -Encoding ascii
