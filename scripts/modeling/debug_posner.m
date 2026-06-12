% debug_posner.m
% clear all; clc;
addpath('/Users/nacho/Documents/MATLAB/spm12');

% Cargar base
mdp_base = build_posner_mdp();

% Simular 1 ensayo (ej: Cue L, Target L, Correcto -> hand_act=2)
cue_idx = 2;
target_idx = 2;
hand_act = 2;
fb_idx = 2;

o1 = [cue_idx; 1; 1];
o2 = [1; 1; 1];
o3 = [1; target_idx; 0]; 
o4 = [1; 1; 0];          
U_trials{1} = [o1, o2, o3, o4]'; 
Y_trials{1} = [1, hand_act];

% M parameter structure
M = struct();
M.L = @(P, M, U, Y) custom_mdp_L(P, M, U, Y);
M.pE.beta = 0; % log(beta)=0 -> beta=1
M.pC.beta = 1/16; 
M.mdp = mdp_base;

% Evaluate at prior
P_test = M.pE;
L = M.L(P_test, M, U_trials, Y_trials);
disp(['Log likelihood: ', num2str(L)]);

% We also want to manually see MDP.P
mdp = mdp_base;
mdp.beta = mdp.beta .* exp(P_test.beta);
mdp.o = U_trials{1};
MDP_out = spm_MDP_VB_X(mdp);

disp('Probabilidad de acciones (MDP.P) para F1=1, todas las F2, t=1:');
disp(MDP_out.P(1,:,1));
disp('Probabilidad de acciones (MDP.P) para F1=1, todas las F2, t=2:');
disp(MDP_out.P(1,:,2));

function L = custom_mdp_L(P, M, U, Y)
    if ~isstruct(P), P = spm_unvec(P, M.pE); end
    mdp = M.mdp;
    mdp.beta = mdp.beta .* exp(P.beta);
    N_trials = numel(U);
    [MDP(1:N_trials)] = deal(mdp);
    for t = 1:N_trials
        MDP(t).o = U{t};
    end
    MDP = spm_MDP_VB_X(MDP);
    L = 0;
    for i = 1:N_trials
        for j = 1:numel(Y{i})
            action_f1 = 1;
            action_f2 = Y{i}(j);
            prob = MDP(i).P(action_f1, action_f2, j);
            disp(['Ensayo ', num2str(i), ' t=', num2str(j), ' P(action)=', num2str(prob)]);
            L = L + log(prob + 1e-16);
        end
    end
end
