import subprocess
import time
import signal
import sys

class NatsServerManager:
    def __init__(self, host="0.0.0.0", port=4222):
        self.host = host
        self.port = port
        self.process = None

    def start(self):
        print(f"Iniciando NATS Server em {self.host}:{self.port}...")

        self.process = subprocess.Popen(
            [
                "nats-server",
                "-a", self.host,
                "-p", str(self.port),

                # Logs mais detalhados
                "-DV",

                # Porta HTTP de monitoramento
                "-m", "8222",

                # Evita imprimir payloads gigantes completos no trace
                "--max_traced_msg_len", "2048",
            ],
            stdout=None,
            stderr=None,
        )

        time.sleep(1)

        if self.process.poll() is None:
            print("✅ NATS Server iniciado com sucesso.")
            print("📊 Monitoramento: http://localhost:8222")
        else:
            print("❌ Falha ao iniciar o NATS Server.")
            sys.exit(1)

    def stop(self):
        if self.process:
            print("Encerrando NATS Server...")
            self.process.send_signal(signal.SIGTERM)
            self.process.wait()
            print("✅ NATS Server encerrado.")

if __name__ == "__main__":
    server = NatsServerManager(host="0.0.0.0", port=4222)

    try:
        server.start()
        print("Servidor rodando. Ctrl+C para parar.")
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        server.stop()