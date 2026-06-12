% debug_subject.m
% clear all; clc;
addpath('/Users/nacho/Documents/MATLAB/spm12');

opts = detectImportOptions('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/01.preprocessed/posner_clean_dataset.csv');
df = readtable('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/01.preprocessed/posner_clean_dataset.csv', opts);

if iscell(df.overt_violation_w1), df.overt_violation_w1 = strcmp(df.overt_violation_w1, 'True'); end
if iscell(df.overt_break_w2), df.overt_break_w2 = strcmp(df.overt_break_w2, 'True'); end
if iscell(df.manual_rt_ms), df.manual_rt_ms = str2double(df.manual_rt_ms); end
if iscell(df.correct), df.correct = strcmp(df.correct, 'True'); end

df = df(~isnan(df.manual_rt_ms), :);
df = df(df.overt_violation_w1 == 0 & df.overt_break_w2 == 0, :);
df = df(df.manual_rt_ms > 150 & df.manual_rt_ms < 1500, :);

subjects = unique(df.subject_id);
subj = subjects{1}; % Primer sujeto
subj_data = df(strcmp(df.subject_id, subj), :);
N_trials = height(subj_data);

mdp_base = build_posner_mdp();
U_trials = cell(1, N_trials);
Y_trials = cell(1, N_trials);

for t = 1:N_trials
    cue_str = subj_data.cue{t};
    tloc_str = subj_data.tloc{t};
    correct = subj_data.correct(t);
    
    if strcmp(cue_str, 'L'), cue_idx = 2; elseif strcmp(cue_str, 'R'), cue_idx = 3; else, cue_idx = 1; end
    if strcmp(tloc_str, 'L'), target_idx = 2; else, target_idx = 3; end
    if target_idx == 2
        if correct, hand_act = 2; else, hand_act = 3; end
    else
        if correct, hand_act = 3; else, hand_act = 2; end
    end
    if correct, fb_idx = 2; else, fb_idx = 3; end
    
    o1 = [cue_idx; 1; 1];
    o2 = [1; 1; 1];
    o3 = [1; target_idx; 0];
    o4 = [1; 1; 0];
    
    U_trials{t} = [o1, o2, o3, o4]'; 
    Y_trials{t} = [1, hand_act]; 
end

M = struct();
M.L = @(P, M, U, Y) custom_mdp_L(P, M, U, Y);
M.pE.beta = 0; 
M.pC.beta = 1/16; 
M.mdp = mdp_base;

disp('Llamando a custom_mdp_L con pE...');
L_prior = M.L(M.pE, M, U_trials, Y_trials);
disp(['Log likelihood prior: ', num2str(L_prior)]);

disp('Ejecutando Variational Laplace...');
try
    [Ep, Cp, F] = spm_nlsi_Newton(M, U_trials, Y_trials);
    disp('INVERSIÓN EXITOSA');
    disp(['Ep.beta = ', num2str(Ep.beta)]);
    disp(['Cp = ', num2str(Cp)]);
    disp(['F = ', num2str(F)]);
catch ME
    disp(['ERROR: ', ME.message]);
end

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
            if isnan(prob)
                disp(['Encontrado NaN en MDP(', num2str(i), ').P']);
            end
            L = L + log(prob + 1e-16);
        end
    end
end
