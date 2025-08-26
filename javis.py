#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Mission2-task8 (온라인 STT, 모델 다운로드 불필요)
- recordings 폴더의 WAV 파일을 10초 단위로 나눠 Google Web Speech API로 인식
- 각 조각의 시작 시각(초)과 인식 텍스트를 CSV(time,text)로 저장
- 외부 라이브러리: SpeechRecognition (그 외 표준 라이브러리만 사용)
- 기본 경로 고정: recordings/
- 인터넷 연결 필요, 길이·호출에 따라 제한/오류가 날 수 있음(코드에서 안전 처리)
"""

import sys
import csv
import json
import wave
from pathlib import Path
from typing import Generator, Tuple

try:
    import speech_recognition as sr
except ImportError:
    print('[ERROR] SpeechRecognition이 설치되어 있지 않습니다. 다음 명령으로 설치하세요:\n'
          '  python -m pip install SpeechRecognition')
    sys.exit(1)


RECORDINGS_DIR = Path('recordings')   # 녹음 파일 폴더
AUDIO_EXTS = {'.wav'}
CHUNK_SECONDS = 10                    # 1조각 길이(초). 필요 시 5~15 사이로 조정 권장.
LANGUAGE = 'ko-KR'                    # 인식 언어(한국어)


def list_wav_files(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS]
    files.sort()
    return files


def get_wav_params(path: Path) -> Tuple[int, int, int, str, int]:
    with wave.open(str(path), 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        comptype = wf.getcomptype()
        nframes = wf.getnframes()
    return n_channels, sampwidth, framerate, comptype, nframes


def iter_wav_chunks(path: Path, chunk_seconds: int) -> Generator[Tuple[float, bytes], None, None]:
    """
    WAV 파일을 고정 길이(초)로 잘라 (조각 시작 시각, 오디오 바이트)를 생성.
    - 표준 wave 모듈만 사용.
    - 모노·PCM만 지원(스테레오/압축은 예외).
    """
    with wave.open(str(path), 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        comptype = wf.getcomptype()

        if n_channels != 1:
            raise ValueError(f'모노 WAV만 지원합니다(채널수={n_channels}). 파일: {path.name}')
        if comptype not in ('NONE',):
            raise ValueError(f'압축되지 않은 PCM WAV만 지원합니다(comptype={comptype}). 파일: {path.name}')

        frames_per_chunk = int(framerate * chunk_seconds)
        bytes_per_frame = n_channels * sampwidth

        start_frame = 0
        while True:
            frames = wf.readframes(frames_per_chunk)
            if not frames:
                break
            start_time = start_frame / float(framerate)
            yield start_time, frames
            start_frame += len(frames) // bytes_per_frame


def transcribe_chunk(recognizer: sr.Recognizer, raw_bytes: bytes, framerate: int, sampwidth: int) -> str:
    """
    오디오 바이트를 SpeechRecognition의 AudioData로 감싸 Google Web Speech API로 인식.
    - 빈 구간/잡음일 때는 빈 문자열을 반환.
    """
    audio = sr.AudioData(raw_bytes, framerate, sampwidth)
    try:
        text = recognizer.recognize_google(audio, language=LANGUAGE)
        return text.strip()
    except sr.UnknownValueError:
        return ''
    except sr.RequestError as exc:
        # 네트워크/쿼터 문제 등은 메시지 남기고 빈 문자열
        print(f'      [WARN] 네트워크/요청 오류: {exc}')
        return ''


def transcribe_file_to_csv(wav_path: Path) -> Path:
    """
    단일 WAV 파일을 청크 단위로 인식하여 CSV로 저장.
    - CSV 컬럼: time(초), text
    - 저장 위치/이름: 원본 파일과 동일, 확장자만 .csv
    """
    n_channels, sampwidth, framerate, comptype, nframes = get_wav_params(wav_path)
    if n_channels != 1:
        raise ValueError(f'모노 WAV만 지원합니다(채널수={n_channels}). 파일: {wav_path.name}')
    if comptype not in ('NONE',):
        raise ValueError(f'압축되지 않은 PCM WAV만 지원합니다(comptype={comptype}). 파일: {wav_path.name}')

    recognizer = sr.Recognizer()
    rows: list[tuple[float, str]] = []

    for start_time, chunk in iter_wav_chunks(wav_path, CHUNK_SECONDS):
        text = transcribe_chunk(recognizer, chunk, framerate, sampwidth)
        if text:
            rows.append((start_time, text))

    csv_path = wav_path.with_suffix('.csv')
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['time', 'text'])
        for t, tx in rows:
            writer.writerow([f'{t:.2f}', tx])

    return csv_path


def main() -> None:
    print('[INFO] 기본 폴더 확인')
    print(f'  - recordings: {RECORDINGS_DIR.resolve()}')

    wav_files = list_wav_files(RECORDINGS_DIR)
    if not wav_files:
        print(f'[INFO] 처리할 WAV 파일이 없습니다: {RECORDINGS_DIR}')
        return

    print(f'[INFO] 발견된 파일 수: {len(wav_files)}')
    for i, wav_path in enumerate(wav_files, start=1):
        print(f'  ({i}/{len(wav_files)}) {wav_path.name} 처리 중...')
        try:
            out_csv = transcribe_file_to_csv(wav_path)
            print(f'    -> 저장 완료: {out_csv.name}')
        except Exception as exc:
            print(f'    [ERROR] 실패: {exc}')

    print('[INFO] 모든 처리가 끝났습니다.')


if __name__ == '__main__':
    main()


