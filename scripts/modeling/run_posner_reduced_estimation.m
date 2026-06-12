%% Run posner REDUCED estimation: 
% 1. Loads posner_mdp_base.mat
% 2. Wraps the trial-by-trial evolution of the experiment
% 3. Calls the REDUCED estimation function to fit ONLY psi, cue_val, beta, alpha.
% 4. Saves results for Model Comparison

% clear all; clc; close all

script_dir = fileparts(mfilename('fullpath'));
if ~isempty(script_dir)
    addpath(script_dir);
end
base_folder_path = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/';

load([base_folder_path '02.initial_conditions_structures/posner_mdp_base.mat'],'MDP')
base_MDP = MDP; 

dataFile = [base_folder_path '01.preprocessed/posner_clean_dataset.csv']; 

if isfile(dataFile)
    data = readtable(dataFile);
    disp('Dataset loaded correctly.');
else
    warning('Dataset not found!');
    return;
end

subjects = unique(data.subject_id); 
num_subjects = length(subjects);
fprintf('Found %d subjects for REDUCED estimation.\n', num_subjects);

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
        
        if strcmp(corr,"True")
            response_side = tloc;
        else
            if strcmp(tloc, "L")
                response_side = "R";
            else
                response_side = "L";
            end
        end

        if strcmp(cue, "L")
            cue_obs = 2;
        elseif strcmp(cue, "R")
            cue_obs = 3;
        else
            cue_obs = 1; 
        end
        
        if strcmp(tloc, "L")
            targ_obs = 2;
        else
            targ_obs = 3;
        end
        
        if strcmp(response_side, "L")
            resp_obs = 2;
        else
            resp_obs = 3;
        end
        
        o = zeros(3, 3);
        o(1, 1) = cue_obs;
        o(2, 1) = 1; 
        o(3, 1) = 1; 
        
        o(1, 2) = 1; 
        o(2, 2) = targ_obs; 
        o(3, 2) = 1; 
        
        o(:, 3) = 0;
        MDP_sub(t).o = o;

        u = zeros(2, 2);
        u(1, 1) = 1; 
        u(1, 2) = 1; 
        u(2, 1) = 1; 
        u(2, 2) = resp_obs; 
        MDP_sub(t).u = u;
        
        % Save Reaction Time for completion, although it won't be used by reduced model
        MDP_sub(t).rt = rt;
    end
    
    valid_idx = ~cellfun(@isempty, {MDP_sub.o});
    MDP_sub = MDP_sub(valid_idx);
    MDP_subjects{s} = MDP_sub;
end

fprintf('\nStarting REDUCED Parameter Estimation for all subjects...\n');

if exist('GLOBAL_DEBUG_MODE', 'var') && GLOBAL_DEBUG_MODE
    DEBUG_MODE = true;
else
    DEBUG_MODE = false; 
end

if DEBUG_MODE
    num_subjects = 1;
    fprintf('=== DEBUG MODE ENABLED: Running only for Subject 1 ===\n');
end

empty_result = struct('subject_id', NaN, 'psi', NaN, 'cue_val', NaN, 'beta', NaN, 'alpha', NaN, 'FreeEnergy', NaN, 'Cp', []);
estimation_results = repmat(empty_result, num_subjects, 1);

parfor s = 1:num_subjects
    fprintf('  Estimating REDUCED model for subject %d/%d...\n', s, num_subjects);
    
    DCM = struct();
    DCM.MDP = MDP_subjects{s};
    
    try
        [Ep, Cp, F] = Estimate_posner_reduced(DCM);
        
        estimation_results(s).subject_id = subjects{s};
        estimation_results(s).psi        = Ep.psi;
        estimation_results(s).cue_val    = Ep.cue_val;
        estimation_results(s).beta       = Ep.beta;
        estimation_results(s).alpha      = Ep.alpha;
        estimation_results(s).FreeEnergy = F;
        estimation_results(s).Cp         = Cp;
        
        fprintf('    [Subj %d] psi: %.3f | cue_val: %.3f | beta: %.3f | alpha: %.3f | F: %.2f\n', ...
                s, Ep.psi, Ep.cue_val, Ep.beta, Ep.alpha, F);
    catch ME
        fprintf('    [!] Error estimating subject %d: %s\n', s, ME.message);
        estimation_results(s).subject_id = subjects{s};
        estimation_results(s).psi        = NaN;
        estimation_results(s).cue_val    = NaN;
        estimation_results(s).beta       = NaN;
        estimation_results(s).alpha      = NaN;
        estimation_results(s).FreeEnergy = NaN;
        estimation_results(s).Cp         = [];
    end
end

csv_results = rmfield(estimation_results, 'Cp');
results_table = struct2table(csv_results);
results_csv_file = [base_folder_path '03.results/posner_reduced_parameters.csv'];
results_mat_file = [base_folder_path '03.results/posner_reduced_parameters.mat'];

if ~exist([base_folder_path '03.results/'], 'dir')
    mkdir([base_folder_path '03.results/']);
end

writetable(results_table, results_csv_file);
save(results_mat_file, 'estimation_results');
fprintf('\nEstimation complete! Results saved to:\n  - %s\n  - %s\n', results_csv_file, results_mat_file);
