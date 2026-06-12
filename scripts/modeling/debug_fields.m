% debug_fields.m
addpath('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/01.dev/03.modeling/');
load('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/02.initial_conditions_structures/posner_mdp_base.mat', 'MDP');
MDP.alpha = 4;
mdp_solved = spm_MDP_VB_X(MDP);
disp(fieldnames(mdp_solved));
quit;
