%% Run posner BASELINE estimations: 
% 1. Learning Only Model
% 2. Null Model
% 3. Split Tau Model

% clear all; clc; close all

script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir)
    addpath(script_dir);
end
base_folder_path = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/';

load([base_folder_path '02.initial_conditions_structures/posner_mdp_base.mat'],'MDP')
base_MDP = MDP; 

dataFile = [base_folder_path '01.preprocessed/posner_clean_dataset.csv']; 
data = readtable(dataFile);
subjects = unique(data.subject_id); 
num_subjects = length(subjects);

if exist('GLOBAL_DEBUG_MODE', 'var') && GLOBAL_DEBUG_MODE
    DEBUG_MODE = true;
else
    DEBUG_MODE = false; 
end

if DEBUG_MODE
    num_subjects = 1;
    fprintf('=== DEBUG MODE ENABLED: Running only for Subject 1 ===\n');
end

MDP_subjects = cell(1, num_subjects);
for s = 1:num_subjects
    sub_data = data(strcmp(data.subject_id, subjects{s}), :);
    num_trials = height(sub_data);
    MDP_sub = repmat(base_MDP, 1, num_trials);
    for t = 1:num_trials
        cue  = string(sub_data.cue(t));         
        tloc = string(sub_data.tloc(t));        
        corr = string(sub_data.correct(t));             
        rt   = sub_data.manual_rt_ms(t) / 1000; 
        
        if strcmp(corr,"True"); response_side = tloc; else; if strcmp(tloc, "L"); response_side = "R"; else; response_side = "L"; end; end
        if strcmp(cue, "L"); cue_obs = 2; elseif strcmp(cue, "R"); cue_obs = 3; else; cue_obs = 1; end
        if strcmp(tloc, "L"); targ_obs = 2; else; targ_obs = 3; end
        if strcmp(response_side, "L"); resp_obs = 2; else; resp_obs = 3; end
        
        o = zeros(3, 3);
        o(1, 1) = cue_obs; o(2, 1) = 1; o(3, 1) = 1; 
        o(1, 2) = 1; o(2, 2) = targ_obs; o(3, 2) = 1; 
        o(:, 3) = 0;
        MDP_sub(t).o = o;

        u = zeros(2, 2);
        u(1, 1) = 1; u(1, 2) = 1; 
        u(2, 1) = 1; u(2, 2) = resp_obs; 
        MDP_sub(t).u = u;
        MDP_sub(t).rt = rt;
    end
    valid_idx = ~cellfun(@isempty, {MDP_sub.o});
    MDP_subjects{s} = MDP_sub(valid_idx);
end

% A. LEARNING ONLY
fprintf('\n--- Estimating LEARNING ONLY model ---\n');
empty_result = struct('subject_id', NaN, 'cue_val', NaN, 'beta', NaN, 'alpha', NaN, 'FreeEnergy', NaN);
est_learning = repmat(empty_result, num_subjects, 1);
parfor s = 1:num_subjects
    DCM = struct(); DCM.MDP = MDP_subjects{s};
    try
        [Ep, Cp, F] = Estimate_posner_learning_only(DCM);
        est_learning(s).subject_id = subjects{s}; est_learning(s).cue_val = Ep.cue_val; 
        est_learning(s).beta = Ep.beta; est_learning(s).alpha = Ep.alpha; est_learning(s).FreeEnergy = F;
    catch
    end
end
writetable(struct2table(est_learning), [base_folder_path '03.results/posner_learning_only_parameters.csv']);

% B. NULL MODEL
fprintf('\n--- Estimating NULL model ---\n');
empty_result_n = struct('subject_id', NaN, 'FreeEnergy', NaN);
est_null = repmat(empty_result_n, num_subjects, 1);
parfor s = 1:num_subjects
    DCM = struct(); DCM.MDP = MDP_subjects{s};
    try
        [Ep, Cp, F] = Estimate_posner_null(DCM);
        est_null(s).subject_id = subjects{s}; est_null(s).FreeEnergy = F;
    catch
    end
end
writetable(struct2table(est_null), [base_folder_path '03.results/posner_null_parameters.csv']);

% C. SPLIT TAU MODEL
fprintf('\n--- Estimating SPLIT TAU model ---\n');
empty_result_st = struct('subject_id', NaN, 'psi', NaN, 'cue_val', NaN, 'beta', NaN, 'alpha', NaN, 'tau_valid', NaN, 'tau_invalid', NaN, 'FreeEnergy', NaN);
est_split = repmat(empty_result_st, num_subjects, 1);
parfor s = 1:num_subjects
    DCM = struct(); DCM.MDP = MDP_subjects{s};
    try
        [Ep, Cp, F] = Estimate_posner_split_tau(DCM);
        est_split(s).subject_id = subjects{s}; est_split(s).psi = Ep.psi; est_split(s).cue_val = Ep.cue_val; 
        est_split(s).beta = Ep.beta; est_split(s).alpha = Ep.alpha; 
        est_split(s).tau_valid = Ep.tau_valid; est_split(s).tau_invalid = Ep.tau_invalid; est_split(s).FreeEnergy = F;
    catch
    end
end
writetable(struct2table(est_split), [base_folder_path '03.results/posner_split_tau_parameters.csv']);
