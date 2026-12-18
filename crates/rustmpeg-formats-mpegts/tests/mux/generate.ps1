# Regenerates the MPEG-TS muxer oracle fixtures in this directory.
#
# Requires FFmpeg 9.1 on PATH (the reference used: gyan.dev 9.1-full_build).
# Every transport stream is written with `-muxdelay 0 -muxpreload 0` so the C
# muxer performs no timestamp shift; the timestamps stored in the file are the
# ones the muxer received. Exception: mpeg2_mp2_copyts.ts uses the default
# 0.7 s delay together with -mpegts_copyts 1 (no shift is applied then).
#
# `.order` files are the oracle's packet sequence
# (`ffprobe -show_entries packet=stream_index,pts,dts,size,flags`) and let the
# test feed our muxer exactly the packets/order the C muxer saw.
#
# Usage: pwsh -File generate.ps1

$ErrorActionPreference = 'Stop'
$ffmpeg = 'ffmpeg'
$ffprobe = 'ffprobe'

$v = @('-f', 'lavfi', '-i', 'testsrc2=size=64x48:rate=25')
$a = @('-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000')
$t = @('-t', '0.2')
$va = $v + $a + $t
$vd = $v + $t
$ad = $a + $t
$zero = @('-muxdelay', '0', '-muxpreload', '0')

function Encode([string[]]$args) {
    & $ffmpeg -hide_banner -loglevel error -y @args
}

# --- full-file byte-identical round trips -----------------------------------
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2') + $zero + @('-f', 'mpegts', 'mpeg2_mp2.ts'))
Encode ($vd + @('-c:v', 'mpeg2video') + $zero + @('-f', 'mpegts', 'mpeg2_only.ts'))
Encode ($ad + @('-c:a', 'mp2') + $zero + @('-f', 'mpegts', 'mp2_only.ts'))
Encode ($va + @('-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac') + $zero + @('-f', 'mpegts', 'h264_aac.ts'))
Encode ($va + @('-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'ac3') + $zero + @('-f', 'mpegts', 'h264_ac3.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-muxrate', '1000000') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_cbr.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-muxrate', '1000000', '-mpegts_pcr_pid', '0x1e0') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_cbr_pcrpid.ts'))
Encode (@('-f', 'lavfi', '-i', 'testsrc2=size=64x48:rate=25', '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000',
    '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=44100', '-map', '0:v', '-map', '1:a', '-map', '2:a', '-t', '0.2',
    '-c:v', 'mpeg2video', '-c:a', 'mp2') + $zero + @('-f', 'mpegts', 'multi3.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-pcr_period', '40') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_pcr40.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2',
    '-mpegts_transport_stream_id', '2', '-mpegts_original_network_id', '0x1234',
    '-mpegts_service_id', '5', '-mpegts_service_type', '0x11',
    '-mpegts_pmt_start_pid', '0x1200', '-mpegts_start_pid', '0x200') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_opts.ts'))
Encode ($ad + @('-c:a', 'ac3', '-mpegts_flags', 'system_b') + $zero + @('-f', 'mpegts', 'ac3_systemb.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-mpegts_pcr_pid', '0x1e0') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_pcrpid.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-mpegts_flags', 'initial_discontinuity') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_discont.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-tables_version', '3') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_tables.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-mpegts_flags', 'omit_rai') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_norai.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-mpegts_flags', 'pat_pmt_at_frames') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_atframes.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-pes_payload_size', '1000') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_pessize.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-mpegts_copyts', '1', '-muxdelay', '0.7', '-muxpreload', '0.7') + @('-f', 'mpegts', 'mpeg2_mp2_copyts.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'mp2', '-pat_period', '0.05', '-sdt_period', '0.1') + $zero + @('-f', 'mpegts', 'mpeg2_mp2_periods.ts'))
Encode ($va + @('-c:v', 'mpeg2video', '-c:a', 'ac3') + $zero + @('-f', 'mpegts', 'mpeg2_ac3_m2ts.m2ts'))

# --- codec / descriptor matrix ----------------------------------------------
Encode ($ad + @('-c:a', 'aac') + $zero + @('-f', 'mpegts', 'aac_only.ts'))
Encode ($ad + @('-c:a', 'ac3') + $zero + @('-f', 'mpegts', 'ac3_only.ts'))
Encode ($ad + @('-c:a', 'eac3') + $zero + @('-f', 'mpegts', 'eac3_only.ts'))
Encode ($ad + @('-c:a', 'libopus') + $zero + @('-f', 'mpegts', 'opus_only.ts'))
Encode ($ad + @('-c:a', 'dca', '-strict', '-2') + $zero + @('-f', 'mpegts', 'dts_only.ts'))
Encode ($vd + @('-c:v', 'libx265', '-preset', 'ultrafast', '-x265-params', 'log-level=none') + $zero + @('-f', 'mpegts', 'hevc_only.ts'))
Encode ($vd + @('-c:v', 'mpeg4') + $zero + @('-f', 'mpegts', 'mpeg4_only.ts'))
Encode ($vd + @('-c:v', 'libxavs2') + $zero + @('-f', 'mpegts', 'avs2_only.ts'))
Encode ($ad + @('-c:a', 'mp2', '-metadata:s:a', 'language=fra', '-disposition:a', 'hearing_impaired') + $zero + @('-f', 'mpegts', 'mp2_lang.ts'))

# --- oracle packet manifests ------------------------------------------------
Get-ChildItem *.ts, *.m2ts | ForEach-Object {
    $order = & $ffprobe -hide_banner -loglevel error -show_entries packet=stream_index,pts,dts,size,flags -of csv=p=0 $_.Name
    $out = Join-Path $PSScriptRoot (($_.BaseName) + '.order')
    Set-Content -Path $out -Value $order -Encoding ascii
}
