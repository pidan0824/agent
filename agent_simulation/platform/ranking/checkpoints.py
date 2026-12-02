"""Strict ranking checkpoint loading shared by upstream-compatible model classes."""
import torch


def load_checkpoint(model, path, *, assign=False):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        state = checkpoint.get('model_state_dict', checkpoint)
        expected = model.state_dict()
        missing, unexpected = set(expected) - set(state), set(state) - set(expected)
        wrong_shapes = [key for key in expected.keys() & state.keys()
                        if expected[key].shape != state[key].shape]
        if missing or unexpected or wrong_shapes:
            raise ValueError(f'Checkpoint differs: missing={sorted(missing)}, '
                             f'unexpected={sorted(unexpected)}, wrong_shapes={sorted(wrong_shapes)}')
        return model.load_state_dict(state, strict=True, assign=assign)
    except Exception as error:
        error.add_note(f'Ranking checkpoint load failed: {path}')
        raise


class CheckpointLoading:
    def load_model(self, model_path):
        return load_checkpoint(self, model_path)
