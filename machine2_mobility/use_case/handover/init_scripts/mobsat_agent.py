import asyncio
from kernel.agent import AgentController
from kernel.agent import ExecutionMode
from use_case.handover.modules.mobsat.mobsat import MobSatModule
async def main():

    module = MobSatModule(config_path="use_case/handover/configs/mobsat_config.json")
    agent = AgentController(
        agent_name=module.module_name,
        module_instance=module,
        nats_url="nats://localhost:4222",
        execution_mode=ExecutionMode.STEP_DRIVEN
    )
    await agent.run()

if __name__ == "__main__":
    asyncio.run(main())