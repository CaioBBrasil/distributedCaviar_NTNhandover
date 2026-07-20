import asyncio
import json
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Any


@dataclass
class SyncConfig:
    enabled: bool = True
    output_topic: str = "synchronizator.message"
    buffer_size: int = 10000
    epsilon: float = 1e-4
    topics: Dict[str, List[str]] = None  # group -> [topic1, topic2, ...]


class MessageSynchronizer:
    """
    Feature do Core:
      - subscribe em N tópicos
      - buffer por tópico
      - quando todos têm dados, sincroniza por timestamp e publica saída
    """

    def __init__(self, nc, cfg: SyncConfig, logger):
        self.nc = nc
        self.cfg = cfg
        self.logger = logger

        self._lock = asyncio.Lock()

        # buffers por tópico (topic -> deque de dicts já decodificados)
        self.buffers: Dict[str, deque] = {}
        self.subscribed_topics: List[str] = []

    async def start(self):
        if not self.cfg.enabled:
            self.logger.info("MessageSynchronizerFeature desabilitado.")
            return

        if not self.cfg.topics:
            self.logger.warning("MessageSynchronizerFeature: cfg.topics vazio; nada para assinar.")
            return

        # achata os tópicos
        self.subscribed_topics = [t for group in self.cfg.topics.values() for t in group]
        self.buffers = {t: deque(maxlen=self.cfg.buffer_size) for t in self.subscribed_topics}

        # registra subscriptions
        for t in self.subscribed_topics:
            await self.nc.subscribe(t, cb=self._make_cb(t))

        self.logger.info(
            f"MessageSynchronizerFeature ativo. Subscribed em {len(self.subscribed_topics)} tópicos. "
            f"Output -> {self.cfg.output_topic}"
        )

    def _make_cb(self, topic: str):
        async def _cb(msg):
            await self._on_message(msg, topic)
        return _cb

    async def _on_message(self, msg, topic: str):
        # decode payload (assumindo JSON bytes)
        try:
            data = json.loads(msg.data.decode())
        except Exception:
            self.logger.warning(f"MessageSynchronizerFeature: payload inválido em {topic}: {msg.data!r}")
            return

        # precisa de timestamp
        ts = data.get("timestamp")
        if ts is None:
            self.logger.warning(f"MessageSynchronizerFeature: mensagem sem 'timestamp' em {topic}: {data}")
            return

        # guarda
        self.buffers[topic].append(data)
        
        # se algum buffer vazio, não sincroniza
        if any(len(buf) == 0 for buf in self.buffers.values()):
            return

        # sincroniza serializado pra evitar duas syncs ao mesmo tempo
        async with self._lock:
            # pode ter ficado vazio depois do await do lock; re-checa
            if any(len(buf) == 0 for buf in self.buffers.values()):
                return
            await self._sync_and_publish()

    async def _sync_and_publish(self):
        # Step 1: buffer com menor length
        smallest_topic = min(self.buffers, key=lambda k: len(self.buffers[k]))
        ref_msg = self.buffers[smallest_topic].popleft()
        ref_time = ref_msg["timestamp"]

        # extrai "valor" principal: primeiro campo que não seja timestamp
        ref_value = self._extract_value(ref_msg)
        sync_entry: Dict[str, Any] = {smallest_topic: ref_value}

        # Step 2: para cada outro buffer, acha timestamp mais próximo
        for topic, buf in self.buffers.items():
            if topic == smallest_topic:
                continue

            closest = None
            min_diff = float("inf")

            # linear scan (igual ao seu)
            # OBS: vamos consumir itens com popleft e guardar os não-usados de volta (para não perder tudo)
            tmp = []
            while len(buf) > 0:
                m = buf.popleft()
                tmp.append(m)
                t = m["timestamp"]
                diff = abs(t - ref_time)
                if diff < min_diff:
                    min_diff = diff
                    closest = m
                if diff < self.cfg.epsilon:
                    break

            # devolve os itens não usados (exceto o escolhido) pro buffer mantendo ordem
            # estratégia simples: reappend tudo e remove 1 ocorrência do closest
            # (para buffers grandes, pode otimizar depois)
            for m in tmp:
                buf.appendleft(m)
            # buf agora está invertido; vamos corrigir: (deques não tem reverse in-place fácil sem custo)
            # solução: reconstrói preservando ordem original
            restored = list(buf)
            restored.reverse()
            buf.clear()
            buf.extend(restored)

            # remove o closest (uma vez) se existir no buffer
            if closest is not None:
                try:
                    buf.remove(closest)
                except ValueError:
                    pass

            sync_entry[topic] = self._extract_value(closest) if closest else None

        sync_entry["timestamp"] = ref_time

        # monta fmsg no formato do seu código
        fmsg = {"message": {}, "timestamp": ref_time}
        for key, value in sync_entry.items():
            if key == "timestamp":
                continue
           
            parts = key.split(".")
            group = parts[2] if len(parts) > 2 else key
            
            for auxkey, auxvalue in value.items():
                fmsg["message"].setdefault(group, {})[auxkey] = auxvalue
                
        await self.nc.publish(self.cfg.output_topic, json.dumps(fmsg).encode())
        # opcional: flush para debug
        # await self.nc.flush(timeout=1)

    @staticmethod
    def _extract_value(msg: Optional[dict]):
        if not msg:
            return None
        # pega o primeiro campo que não seja timestamp
        for k, v in msg.items():
            if k != "timestamp":
                return v
        return None