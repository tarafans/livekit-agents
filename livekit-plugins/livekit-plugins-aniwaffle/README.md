# Aniwaffle plugin for LiveKit Agents

Support for text-to-speech with [Aniwaffle](https://aniwaffle.com/) in LiveKit Agents. Aniwaffle's Waffle models speak expressive, anime-style Japanese, and English.

See the [Aniwaffle docs](https://aniwaffle.com/docs) for the API, models and voices.

## Installation

```bash
pip install livekit-plugins-aniwaffle
```

## Pre-requisites

You'll need an API key from Aniwaffle. It can be set as an environment variable: `ANIWAFFLE_API_KEY`. You can create one in Studio under [API keys](https://aniwaffle.com/app/keys).

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import aniwaffle

session = AgentSession(
    tts=aniwaffle.TTS(voice="builtin_voice_062"),  # Nagi
    # ... stt, llm, etc.
)
```

List the voices your key can use with `GET https://aniwaffle.com/v1/voices`. Every voice works with every model:

| Model | |
| --- | --- |
| `waffle:0.1-preview` | Waffle Mono, the default. |
| `waffle:0.1-flash-preview` | Waffle Mono Flash: starts speaking sooner, with more restrained emotion. |
| `waffle:0.1-stereo-preview` | Waffle Stereo: two-channel audio placed with position tags. |

`sample_rate` can be 24000, 44100 or 48000 (the default).

## Tags

The text can direct the delivery with [Waffle tags](https://aniwaffle.com/docs/emotion-tags), for example from your LLM's instructions:

```text
<happy>I'm so glad you came!</happy> [laughing] <whispering>Let me tell you a secret.</whispering>
```

- Emotion spans: `happy`, `sad`, `angry`, `afraid`, `disgusted`, `surprised`, `embarrassed`.
- Delivery spans: `whispering`, `shouting`.
- Sounds: `[sighing]`, `[gasping]`, `[sniffing]`, `[laughing]`, `[groaning]`, `[crying]`, `[coughing]`.
- Position spans, with Waffle Stereo only: `center`, `left:near`, `left:far`, `right:near`, `right:far`.

Nest spans as position, then emotion, then delivery. The plugin removes any other markup, escapes literal `<`, `[` and `\`, and closes spans left open, so a stray tag never makes a reply silent. A span can cover several sentences; streamed replies are flushed only at sentence ends outside a span.

## Transcripts

LiveKit removes only the markup it knows from transcripts and chat history, so Waffle tags such as `<whispering>` and `[laughing]` show up in the room transcript, and the LLM sees its past replies with some tags removed and others kept. To remove them, override `transcription_node`. Chat history stores the same text, so past replies reach the LLM without tags too:

```python
import re
from collections.abc import AsyncIterable

from livekit.agents import Agent, ModelSettings

WAFFLE_TAG = re.compile(r"</?[a-z]+(?::[a-z]+)?>|\[[a-z]+\]")
UNFINISHED = re.compile(r"[<\[]/?[a-z:]*\Z")


class MyAgent(Agent):
    async def transcription_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterable[str]:
        held = ""
        async for delta in text:
            held += delta
            # keep back a tag that may still be arriving
            cut = m.start() if (m := UNFINISHED.search(held)) else len(held)
            if visible := WAFFLE_TAG.sub("", held[:cut]):
                yield visible
            held = held[cut:]
        if held:
            yield held
```

## Stereo

Waffle Stereo returns two-channel frames and needs a two-channel audio output. With the default mono output, the audio plays back incorrectly:

```python
from livekit.agents import room_io

await session.start(
    agent=agent,
    room=ctx.room,
    room_options=room_io.RoomOptions(
        audio_output=room_io.AudioOutputOptions(sample_rate=48000, num_channels=2),
    ),
)
```

## Region

For listeners in Japan, pass `base_url="https://jp.aniwaffle.com"`.
