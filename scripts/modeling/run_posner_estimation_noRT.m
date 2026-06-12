%% Run posner estimation: 
% 1. Loads posner_mdp_base.mat
% 2. Wraps the trial-by-trial evolution of the experiment, for each
% subject, reading posner_clean_dataset.csv
% 3. Calls the estimation funtion to fit the desired parameters (ψ, ζ, τ y α)
% 4. Plots results

% clear all; clc; close all

% Asegurarnos de que las funciones de estimación están en el path
script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir)
    addpath(script_dir);
end
% Base folder
base_folder_path = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/';

% 1. Load Base MDP Structure
% -------------------------------------------------------------------------
load([base_folder_path '02.initial_conditions_structures/posner_mdp_base.mat'],'MDP')
base_MDP = MDP; % Keep a copy of the base structure

% 2. Load Empirical Data
% -------------------------------------------------------------------------
dataFile = [base_folder_path '01.preprocessed/posner_clean_dataset.csv']; 

if isfile(dataFile)
    data = readtable(dataFile);
    disp('Dataset loaded correctly.');
else
    warning('Dataset not found!');
    return;
end

% Extract unique subjects
subjects = unique(data.subject_id); 
num_subjects = length(subjects);
fprintf('Found %d subjects for estimation.\n', num_subjects);

MDP_subjects = cell(1, num_subjects);

for s = 1:num_subjects
    sub_data = data(strcmp(data.subject_id, subjects{s}), :);
    num_trials = height(sub_data);
    
    % Copy base MDP structure for all trials of this subject
    MDP_sub = repmat(base_MDP, 1, num_trials);
    
    for t = 1:num_trials
        % 1. Extract empirical variables from the dataset for this trial:
        cue  = string(sub_data.cue(t));         % 'N', 'L', 'R'
        tloc = string(sub_data.tloc(t));        % 'L', 'R'
        corr = string(sub_data.correct(t));             % True or False
        rt   = sub_data.manual_rt_ms(t) / 1000; % Convert ms to seconds
        
        % Infer Response from target location and correctness
        if strcmp(corr,"True")
            response_side = tloc;
        else
            if strcmp(tloc, "L")
                response_side = "R";
            else
                response_side = "L";
            end
        end
        


        % Map Cue to M1 (1=none, 2=L, 3=R)
        if strcmp(cue, "L")
            cue_obs = 2;
        elseif strcmp(cue, "R")
            cue_obs = 3;
        else
            cue_obs = 1; % 'N' -> none
        end
        
        % Map Target to M2 (1=none, 2=L, 3=R)
        if strcmp(tloc, "L")
            targ_obs = 2;
        else
            targ_obs = 3;
        end
        
        % Map Response to Hand State (2=Choose L, 3=Choose R)
        if strcmp(response_side, "L")
            resp_obs = 2;
        else
            resp_obs = 3;
        end
        
        % 2. Build Observation Matrix (O)
        % Modalities: M1 (Cue), M2 (Target), M3 (Proprioception)
        o = zeros(3, 3);
        
        % t = 1: Cue + Wait (Target=None, Hand=Wait)
        o(1, 1) = cue_obs;
        o(2, 1) = 1; 
        o(3, 1) = 1; 
        
        % t = 2: Target + Wait (Cue=None, Hand=Wait)
        o(1, 2) = 1; 
        o(2, 2) = targ_obs; 
        o(3, 2) = 1; 
        
        % t=3: Saccade / Response
        % CRITICAL: Set to 0 (unobserved) so the agent doesn't "see" its own action.
        % This forces SPM to calculate policy probabilities based on Expected Free Energy.
        o(:, 3) = 0;
        
        MDP_sub(t).o = o;

        % 3. Build Action Matrix (U)
        % Factors: F1 (World), F2 (Hand)
        u = zeros(2, 2);
        
        u(1, 1) = 1; % Uncontrollable
        u(1, 2) = 1; % Uncontrollable
        
        u(2, 1) = 1; % t1->t2: Wait
        u(2, 2) = resp_obs; % t2->t3: Press L (2) or R (3)
        
        MDP_sub(t).u = u;
        
        % Save Reaction Time for estimation (optional, used in custom likelihood)
        MDP_sub(t).rt = rt;
    end
    
    % Filter out trials that were skipped (e.g. missing responses)
    valid_idx = ~cellfun(@isempty, {MDP_sub.o});
    MDP_sub = MDP_sub(valid_idx);
    
    % Save the subject's structure ready for estimation
    MDP_subjects{s} = MDP_sub;
end

% 4. Parameter Estimation
% -------------------------------------------------------------------------
fprintf('\nStarting Parameter Estimation for all subjects...\n');

% Initialize results structure (pre-allocated for parfor)
empty_result = struct('subject_id', NaN, 'psi', NaN, 'zeta', NaN, 'beta', NaN, 'alpha', NaN, 'FreeEnergy', NaN);
estimation_results = repmat(empty_result, num_subjects, 1);

parfor s = 1:num_subjects
    fprintf('  Estimating parameters for subject %d/%d...\n', s, num_subjects);
    
    % Prepare DCM structure
    DCM = struct();
    DCM.MDP = MDP_subjects{s};
    
    % Run Newton-Gauss estimation
    try
        [Ep, Cp, F] = Estimate_posner_parameters(DCM);
        
        % Store results
        estimation_results(s).subject_id = subjects{s};
        estimation_results(s).psi        = Ep.psi;
        estimation_results(s).zeta       = Ep.zeta;
        estimation_results(s).beta       = Ep.beta;
        estimation_results(s).alpha      = Ep.alpha;
        estimation_results(s).FreeEnergy = F;
        
        fprintf('    [Subj %d] psi: %.3f | zeta: %.3f | beta: %.3f | alpha: %.3f | F: %.2f\n', ...
                s, Ep.psi, Ep.zeta, Ep.beta, Ep.alpha, F);
    catch ME
        fprintf('    [!] Error estimating subject %d: %s\n', s, ME.message);
        estimation_results(s).subject_id = subjects{s};
        estimation_results(s).psi        = NaN;
        estimation_results(s).zeta       = NaN;
        estimation_results(s).beta       = NaN;
        estimation_results(s).alpha      = NaN;
        estimation_results(s).FreeEnergy = NaN;
    end
end

% Convert to table and save
results_table = struct2table(estimation_results);
results_file = [base_folder_path '03.results/posner_estimated_parameters.csv'];
if ~exist([base_folder_path '03.results/'], 'dir')
    mkdir([base_folder_path '03.results/']);
end
writetable(results_table, results_file);
fprintf('\nEstimation complete! Results saved to %s\n', results_file);

% 5. Plot Results
% -------------------------------------------------------------------------