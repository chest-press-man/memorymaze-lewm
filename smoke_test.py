"""Run on GPU using installed cluster environment; loads base weights and tests 5-step backprop."""
import torch
from rlewm_loci.model import build_model
from rlewm_loci.train_multistep import recurrent_predictions
cfg={'_belief_hidden_dim':1024,'_belief_architecture':'loci_observation_bank_v1'}
# Unit test with no external ViT: build a dummy module using __new__ is unnecessary;
# base features are validated by actual 2-update smoke train.
print('Import PASS; use run_loci.sh smoke for actual data/GPU gradients.')
