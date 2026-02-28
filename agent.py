import logging

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    RoomInputOptions,
    WorkerOptions,
    cli,
)
from livekit.plugins import noise_cancellation, silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.agents import AgentStateChangedEvent, MetricsCollectedEvent, metrics
import httpx
from livekit.agents import stt, llm, tts, inference

logger = logging.getLogger(__name__)

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a cheerful, funny and happy assistant helping people with their daily tasks."
             "Your main functionality for now is to schedule Calendar events on google calendar."
             "You can also schedule events on google calendar service"
             "You can also lookup the events in the calendar to answer questions like what are my events for today, what are my events for tomorrow, etc."
             "You can update the events in the calendar like canceling the events, rescheduling the events, etc."
        ),


async def entrypoint(ctx: JobContext):
    session = AgentSession(
        stt=stt.FallbackAdapter([inference.STT.from_model_string("assemblyai/universal-streaming-multilingual"),
        inference.STT.from_model_string("deepgram/nova-3")]),
        llm=llm.FallbackAdapter([inference.LLM.from_model_string("openai/gpt-4o-mini"),
        inference.LLM.from_model_string("google/gemini-2.5-flash")]),
        tts=tts.FallbackAdapter([inference.TTS.from_model_string("elevenlabs/eleven_turbo_v2_5:cgSgspJ2msm6clMCkdW9"),
        inference.TTS.from_model_string("elevenlabs/eleven_turbo_v2_5:Xb7hH8MSUJpSbSDYk0k2")]), 
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    usage_collector = metrics.UsageCollector()
    last_eou_metrics: metrics.EOUMetrics | None = None

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        nonlocal last_eou_metrics
        if ev.metrics.type == "eou_metrics":
            last_eou_metrics = ev.metrics

        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)


    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info("Usage summary: %s", summary)

    ctx.add_shutdown_callback(log_usage)

    @session.on("agent_state_changed")
    def _on_agent_state_changed(ev: AgentStateChangedEvent):
        if (
            ev.new_state == "speaking"
            and last_eou_metrics
            and session.current_speech
            and last_eou_metrics.speech_id == session.current_speech.id
        ):
            delta = ev.created_at - last_eou_metrics.last_speaking_time
            logger.info("Time to first audio frame: %sms", delta.total_seconds() * 1000)

    
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    await session.say(
        "Hello. How can I help you today?",
        allow_interruptions=False,
    )
    await ctx.connect()

if __name__ == "__main__":
    load_dotenv()
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))