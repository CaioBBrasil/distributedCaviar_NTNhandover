from kernel.core import CoreController
import asyncio

config_path = "use_case/handover/configs/general_config.json"
asyncio.run(CoreController(config_path).run())
