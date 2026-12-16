import dataclasses
import logging

from openpi_client import action_chunk_broker
from openpi_client import websocket_client_policy as _websocket_client_policy
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime.agents import policy_agent as _policy_agent
import numpy as np
import tyro
from typing_extensions import override

from examples.aloha_real import constants
from examples.aloha_real import env as _env


@dataclasses.dataclass
class Args:
    host: str = "localhost"
    port: int = 8397

    # Consume the full 30-action VLA chunk before requesting a new one.
    action_horizon: int = constants.ACTION_HORIZON

    num_episodes: int = 1
    max_episode_steps: int = 1000

    # Route actions through the GRU action compensator instead of driving the
    # arms directly. This process only publishes the raw action + SigLIP
    # embedding; examples/aloha_real/deploy_compensator_node_gated.py must be running
    # in a torch-equipped environment to apply the correction and command the
    # arms. Keeping the split means this process needs no torch/openpi install.
    use_compensator: bool = False

    # Direct execution (including in-process GRU). External controller nodes
    # take their own URDF and threshold and gate the final command there.
    urdf: str = "Robot_Assets/aloha_new_description/urdf/aloha_front_tgt.urdf"
    gate_threshold: float = 0.01

    # Legacy in-process compensator: loads the GRU model here instead of in a
    # separate node. Requires torch + the openpi package in *this* environment,
    # which the lightweight examples/aloha_real/.venv deliberately lacks — see
    # --use_compensator for the deployment path.
    compensator_dir: str = ""
    compensator_past_offset: int = constants.PAST_OFFSET
    compensator_device: str = "cuda"
    compensator_memory_mode: str = "long"


def _log_subtask(action: dict) -> None:
    """Log the predicted subtask_label when the config produces one.

    For configs that don't return subtask_label (e.g. standard pi0/pi05) this is
    a no-op.
    """
    sl = action.get("subtask_label")
    if sl is None:
        return
    sl_arr = np.asarray(sl)
    if sl_arr.ndim == 2:
        sl_arr = sl_arr[0]
    label_str = " ".join(f"{v:.3f}" for v in sl_arr)
    logging.info(f"[PRED SUBTASK] {label_str}")


class AlohaRealEnvironmentWithSubtaskPrint(_env.AlohaRealEnvironment):
    """Standard path: AlohaRealEnvironment that also logs subtask_label."""

    @override
    def apply_action(self, action: dict) -> None:
        _log_subtask(action)
        self._ts = self._env.step(action["actions"])


class AlohaRealCompEnvironment(_env.AlohaRealEnvironment):
    """Compensated path: publishes to the compensator node instead of the arms.

    Same observation pipeline as AlohaRealEnvironment (it reuses the inherited
    get_observation); only the action sink differs. The SigLIP embedding is
    forwarded alongside the action because the compensator is conditioned on it.
    """

    def __init__(
        self,
        reset_position=None,
        render_height: int = 224,
        render_width: int = 224,
    ) -> None:
        # Imported here rather than at module scope so the standard path doesn't
        # advertise the compensator topics.
        from examples.aloha_real import real_env_cobot_comp as _real_env_comp

        self._env = _real_env_comp.make_real_env(init_node=True, reset_position=reset_position)
        self._render_height = render_height
        self._render_width = render_width
        self._ts = None

    @override
    def apply_action(self, action: dict) -> None:
        _log_subtask(action)
        self._ts = self._env.step(action["actions"], action.get("image_embedding"))


def main(args: Args) -> None:
    if args.use_compensator and args.compensator_dir:
        raise ValueError(
            "--use_compensator and --compensator_dir are two different ways to run the "
            "compensator; pick one. --use_compensator delegates to "
            "deploy_compensator_node_gated.py (no torch needed here), --compensator_dir runs it "
            "in this process (torch needed here)."
        )

    ws_client_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
    )
    logging.info(f"Server metadata: {ws_client_policy.get_server_metadata()}")

    metadata = ws_client_policy.get_server_metadata()
    if args.use_compensator:
        logging.info("Compensated path: publishing actions to deploy_compensator_node_gated.py")
        env = AlohaRealCompEnvironment(reset_position=metadata.get("reset_pose"))
    else:
        env = AlohaRealEnvironmentWithSubtaskPrint(
            reset_position=metadata.get("reset_pose"), urdf_path=args.urdf, gate_threshold=args.gate_threshold
        )

    policy = action_chunk_broker.ActionChunkBroker(
        policy=ws_client_policy,
        action_horizon=args.action_horizon,
    )
    if args.compensator_dir:
        from examples.aloha_real import compensated_policy as _compensated_policy

        policy = _compensated_policy.CompensatedPolicy(
            policy,
            args.compensator_dir,
            past_offset=args.compensator_past_offset,
            device=args.compensator_device,
            memory_mode=args.compensator_memory_mode,
        )
        logging.info(f"Loaded GRU action compensator from {args.compensator_dir}")

    runtime = _runtime.Runtime(
        environment=env,
        agent=_policy_agent.PolicyAgent(policy=policy),
        subscribers=[],
        max_hz=constants.CONTROL_HZ,
        num_episodes=args.num_episodes,
        max_episode_steps=args.max_episode_steps,
    )

    runtime.run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)
