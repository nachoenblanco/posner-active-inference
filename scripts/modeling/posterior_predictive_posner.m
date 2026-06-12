%% Posterior Predictive Checks (Posner)
% 1. Carga los parámetros estimados (Full Model).
% 2. Inyecta los parámetros en la estructura generativa del sujeto.
% 3. Ejecuta spm_MDP_VB_X para generar comportamiento simulado (1 iteración).
% 4. Compara el comportamiento simulado vs real (Precisión % y TRs).

% clear all; clc; close all

script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir)
    addpath(script_dir);
end
base_folder_path = fullfile(script_dir, '..', '..', '00.data', filesep);

load([base_folder_path '02.initial_conditions_structures/posner_mdp_base.mat'],'MDP')
base_MDP = MDP;

dataFile = [base_folder_path '01.preprocessed/posner_clean_dataset.csv']; 
data = readtable(dataFile);
subjects = unique(data.subject_id); 
num_subjects = length(subjects);

if exist('GLOBAL_DEBUG_MODE', 'var') && GLOBAL_DEBUG_MODE
    num_subjects = 1;
    fprintf('=== DEBUG MODE ENABLED: Checking only 1 subject ===\n');
end

% Load BMS results to find the winning model
bmsFile = [base_folder_path '../BMS_Results.mat'];
if isfile(bmsFile)
    load(bmsFile, 'pxp_p');
    [~, winning_idx] = max(pxp_p);
else
    fprintf('WARNING: BMS_Results.mat not found. Defaulting to Full Model (1).\n');
    winning_idx = 1;
end

% Map index to file and check if it has tau
has_tau = true;
is_split_tau = false;
switch winning_idx
    case 1
        model_name = 'Full Model';
        paramFile = [base_folder_path '03.results/posner_estimated_parameters.csv'];
    case 2
        model_name = 'Split Tau Model';
        paramFile = [base_folder_path '03.results/posner_split_tau_parameters.csv'];
        is_split_tau = true;
    case 3
        model_name = 'Reduced Model';
        paramFile = [base_folder_path '03.results/posner_reduced_parameters.csv'];
        has_tau = false;
    case 4
        model_name = 'Learning Only Model';
        paramFile = [base_folder_path '03.results/posner_learning_only_parameters.csv'];
        has_tau = false;
    case 5
        model_name = 'Null Model';
        paramFile = [base_folder_path '03.results/posner_null_parameters.csv'];
        has_tau = false;
end

fprintf('=== Winning Model for PP Check: %s ===\n', model_name);

if isfile(paramFile)
    est_params = readtable(paramFile);
else
    error('No estimated parameters found for the winning model.');
end

results = struct('subject_id', NaN, 'accuracy_match', NaN, 'rt_r2', NaN, 'rt_rmse', NaN);
results = repmat(results, num_subjects, 1);

p_spat = 0.80;

parfor s = 1:num_subjects
    fprintf('  Posterior Predictive Check para sujeto %d/%d...\n', s, num_subjects);
    
    sub_data = data(strcmp(data.subject_id, subjects{s}), :);
    num_trials = height(sub_data);
    
    sub_params = est_params(strcmp(est_params.subject_id, subjects{s}), :);
    if isempty(sub_params); continue; end
    if any(isnan(sub_params{1, 2:end}))
        fprintf('    [Subj %d] Skipping due to NaN parameters.\n', s);
        continue;
    end
    
    MDP_sim = repmat(base_MDP, 1, num_trials);
    real_actions = zeros(num_trials, 1);
    real_rts     = zeros(num_trials, 1);
    
    for t = 1:num_trials
        cue  = string(sub_data.cue(t));         
        tloc = string(sub_data.tloc(t));        
        corr = string(sub_data.correct(t));             
        rt   = sub_data.manual_rt_ms(t) / 1000; 
        
        if strcmp(corr,"True"); response_side = tloc; else; if strcmp(tloc, "L"); response_side = "R"; else; response_side = "L"; end; end
        if strcmp(cue, "L"); cue_obs = 2; elseif strcmp(cue, "R"); cue_obs = 3; else; cue_obs = 1; end
        if strcmp(tloc, "L"); targ_obs = 2; else; targ_obs = 3; end
        if strcmp(response_side, "L"); resp_obs = 2; else; resp_obs = 3; end
        
        real_actions(t) = resp_obs;
        real_rts(t) = rt;
        
        o = zeros(3, 3);
        o(1, 1) = cue_obs; o(2, 1) = 1; o(3, 1) = 1; 
        o(1, 2) = 1;       o(2, 2) = targ_obs; o(3, 2) = 1; 
        o(:, 3) = 0;
        
        MDP_sim(t).o = o;
        
        % Force estimated parameters depending on model
        if has_tau
            if is_split_tau
                if (cue_obs == 2 && targ_obs == 2) || (cue_obs == 3 && targ_obs == 3)
                    MDP_sim(t).tau = sub_params.tau_valid(1);
                else
                    MDP_sim(t).tau = sub_params.tau_invalid(1);
                end
            else
                MDP_sim(t).tau = sub_params.tau(1);
            end
        end
        
        c_val = sub_params.cue_val(1);
        MDP_sim(t).A{1}(:, 1, 1) = [1 - p_spat; p_spat * c_val; p_spat * (1-c_val)];
        MDP_sim(t).A{1}(:, 2, 1) = [1 - p_spat; p_spat * (1-c_val); p_spat * c_val];
        
        if any(strcmp(est_params.Properties.VariableNames, 'psi'))
            MDP_sim(t).B{1}(:, :, 1) = spm_softmax(sub_params.psi(1) * eye(2));
        else
            MDP_sim(t).B{1}(:, :, 1) = spm_softmax(1.0 * eye(2));
        end
        
        MDP_sim(t).beta  = sub_params.beta(1);
        MDP_sim(t).alpha = sub_params.alpha(1);
    end
    
    % Simulate behavior
    mdp_solved = spm_MDP_VB_X(MDP_sim);
    
    sim_actions = zeros(num_trials, 1);
    sim_rts     = zeros(num_trials, 1);
    
    for t = 1:num_trials
        if isempty(mdp_solved(t).u) || size(mdp_solved(t).u, 2) < 2
            sim_actions(t) = NaN;
            sim_rts(t) = NaN;
        else
            sim_actions(t) = mdp_solved(t).u(2, 2);
            if has_tau
                srt = sum(mdp_solved(t).rt(:));
                sim_rts(t) = (srt * MDP_sim(t).tau) + 0.150; 
            else
                sim_rts(t) = NaN;
            end
        end
    end
    
    % Compare
    acc_match = sum(sim_actions == real_actions) / num_trials;
    
    % Correlation / R2 for RTs (ignoring NaNs)
    if has_tau
        valid_rts = ~isnan(real_rts) & ~isnan(sim_rts);
        if sum(valid_rts) > 2
            r = corrcoef(real_rts(valid_rts), sim_rts(valid_rts));
            rt_r2 = r(1,2)^2;
            rt_rmse = sqrt(mean((real_rts(valid_rts) - sim_rts(valid_rts)).^2));
        else
            rt_r2 = NaN;
            rt_rmse = NaN;
        end
    else
        rt_r2 = NaN;
        rt_rmse = NaN;
    end
    
    results(s).subject_id = subjects{s};
    results(s).accuracy_match = acc_match;
    results(s).rt_r2 = rt_r2;
    results(s).rt_rmse = rt_rmse;
    
    fprintf('    [Subj %d] Acc Match: %.2f%% | RT R2: %.2f | RMSE: %.3fs\n', s, acc_match*100, rt_r2, rt_rmse);
end

writetable(struct2table(results), [base_folder_path '03.results/posner_posterior_predictive.csv']);
fprintf('\nPredictive Checks completos.\n');
