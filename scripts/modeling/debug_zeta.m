% debug_zeta.m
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
subj = subjects{1};
subj_data = df(strcmp(df.subject_id, subj), :);
N_trials = 2; % Just 2 trials for quick testing

mdp_base = build_posner_mdp();
U_trials = cell(1, N_trials);
Y_trials = cell(1, N_trials);

for t = 1:N_trials
    U_trials{t} = zeros(4, 3);
    U_trials{t}(1, :) = [2, 0, 0];
    U_trials{t}(2, :) = [0, 0, 2];
    U_trials{t}(3, :) = [1, 1, 0];
    U_trials{t}(4, :) = [1, 1, 0];
    Y_trials{t} = [1, 2]; 
end

M = struct();
M.L = @(P, M, U, Y) custom_mdp_L_debug(P, M, U, Y);
M.pE.beta  = 0; M.pE.zeta  = 0; M.pE.omega = 0;
M.pC.beta  = 1/16; M.pC.zeta  = 1/16; M.pC.omega = 1/16;
M.mdp = mdp_base;

try
    [Ep, Cp, F] = spm_nlsi_Newton(M, U_trials, Y_trials);
catch ME
    disp(['ERROR DETALLADO: ', ME.message]);
    for i = 1:length(ME.stack)
        disp(['Archivo: ', ME.stack(i).file, ' Linea: ', num2str(ME.stack(i).line)]);
    end
end

function L = custom_mdp_L_debug(P, M, U, Y)
    if ~isstruct(P), P = spm_unvec(P, M.pE); end
    mdp = M.mdp;
    
    safe_p_beta = min(max(P.beta, -10), 6); 
    mdp.beta = mdp.beta .* exp(safe_p_beta);
    
    zeta = spm_Ncdf(P.zeta);
    mdp.A{1}(:, 1, :) = repmat([0; zeta; 1-zeta], 1, 1, 3);
    mdp.A{1}(:, 2, :) = repmat([0; 1-zeta; zeta], 1, 1, 3);
    
    mdp.a = cell(1, numel(mdp.A));
    mdp.a{1} = mdp.A{1} * 100; 
    
    safe_p_omega = min(max(P.omega, -4), 4);
    mdp.omega = exp(safe_p_omega);
    
    N_trials = numel(U);
    [MDP(1:N_trials)] = deal(mdp);
    for t = 1:N_trials
        MDP(t).o = U{t};
    end
    
    MDP = spm_MDP_VB_X(MDP);
    
    L = 0;
    for i = 1:N_trials
        for j = 1:numel(Y{i})
            prob = MDP(i).P(1, Y{i}(j), j);
            L = L + log(prob + 1e-16);
        end
    end
end
