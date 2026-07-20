import asyncio
from kernel.agent import AgentController
from kernel.agent import ExecutionMode
from use_case.handover.modules.ns3.ns3 import NS3Module
async def main():

    module = NS3Module(config_path="use_case/handover/configs/ns3_config.json")
    agent = AgentController(
        agent_name=module.module_name,
        module_instance=module,
        nats_url="nats://localhost:4222",
        execution_mode=ExecutionMode.STEP_DRIVEN
    )
    await agent.run()

if __name__ == "__main__":
    asyncio.run(main())
