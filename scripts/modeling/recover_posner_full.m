%% Parameter Recovery for Posner (Full Model)
% 1. Uses empirical trial sequence of Subject 1 as a template.
% 2. Generates N=32 synthetic subjects with known parameters (psi, cue_val, beta, alpha, tau).
% 3. Simulates behavior AND reaction times using spm_MDP_VB_X.
% 4. Estimates parameters using Estimate_posner_parameters.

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

template_data = data(strcmp(data.subject_id, subjects{1}), :);
num_trials = height(template_data);

if exist('GLOBAL_DEBUG_MODE', 'var') && GLOBAL_DEBUG_MODE
    N_sim = 1;
    fprintf('=== DEBUG MODE ENABLED: Simulating only 1 subject ===\n');
else
    N_sim = 32;
end
fprintf('Starting Parameter Recovery for %d synthetic subjects (POSNER FULL)...\n', N_sim);

% True parameters sampled from reasonable distributions
true_psi     = unifrnd(0.1, 5.0, [N_sim, 1]);
true_cue_val = unifrnd(0.5, 0.95, [N_sim, 1]); % Bounded validities
true_beta    = unifrnd(0.5, 5.0, [N_sim, 1]);
true_alpha   = unifrnd(0.5, 5.0, [N_sim, 1]);
true_tau     = unifrnd(1.0, 10.0, [N_sim, 1]);

p_spat = 0.80; % Base probability of spatial cue vs no cue

recovery_results = struct('sim_id', NaN, 'true_psi', NaN, 'true_cue', NaN, 'true_beta', NaN, 'true_alpha', NaN, 'true_tau', NaN, ...
                          'est_psi', NaN, 'est_cue', NaN, 'est_beta', NaN, 'est_alpha', NaN, 'est_tau', NaN, 'FreeEnergy', NaN);
recovery_results = repmat(recovery_results, N_sim, 1);

parfor s = 1:N_sim
    fprintf('  Simulating and estimating synthetic subject %d/%d...\n', s, N_sim);
    
    MDP_sim = repmat(base_MDP, 1, num_trials);
    
    for t = 1:num_trials
        cue  = string(template_data.cue(t));         
        tloc = string(template_data.tloc(t));        
        
        if strcmp(cue, "L"); cue_obs = 2; elseif strcmp(cue, "R"); cue_obs = 3; else cue_obs = 1; end
        if strcmp(tloc, "L"); targ_obs = 2; else targ_obs = 3; end
        
        o = zeros(3, 3);
        o(1, 1) = cue_obs; o(2, 1) = 1; o(3, 1) = 1; 
        o(1, 2) = 1;       o(2, 2) = targ_obs; o(3, 2) = 1; 
        o(:, 3) = 0;
        
        MDP_sim(t).o = o;
        
        % Force true parameters
        MDP_sim(t).A{1}(:, 1, 1) = [1 - p_spat; p_spat * true_cue_val(s); p_spat * (1-true_cue_val(s))];
        MDP_sim(t).A{1}(:, 2, 1) = [1 - p_spat; p_spat * (1-true_cue_val(s)); p_spat * true_cue_val(s)];
        MDP_sim(t).B{1}(:, :, 1) = spm_softmax(true_psi(s) * eye(2));
        
        MDP_sim(t).beta  = true_beta(s);
        MDP_sim(t).alpha = true_alpha(s);
        MDP_sim(t).tau   = true_tau(s);
    end
    
    % Simulate behavior
    mdp_solved = spm_MDP_VB_X(MDP_sim);
    
    MDP_est = repmat(base_MDP, 1, num_trials);
    
    for t = 1:num_trials
        MDP_est(t).o = MDP_sim(t).o;
        
        % Clamped simulated action
        sim_action = mdp_solved(t).u(2, 2);
        u = zeros(2, 2);
        u(1, 1) = 1; u(1, 2) = 1;
        u(2, 1) = 1; u(2, 2) = sim_action; 
        MDP_est(t).u = u;
        
        % Clamped simulated RT (with some random Gaussian noise to match empirical reality)
        sim_rt = sum(mdp_solved(t).rt(:));
        predicted_rt_s = (sim_rt * true_tau(s)) + 0.150; % NDT
        simulated_empirical_rt = normrnd(predicted_rt_s, 0.050); % 50ms std noise
        
        % Avoid negative RTs
        if simulated_empirical_rt < 0.100
            simulated_empirical_rt = 0.100;
        end
        
        MDP_est(t).rt = simulated_empirical_rt;
    end
    
    DCM = struct();
    DCM.MDP = MDP_est;
    
    try
        [Ep, Cp, F] = Estimate_posner_parameters(DCM);
        
        recovery_results(s).sim_id = s;
        recovery_results(s).true_psi   = true_psi(s);
        recovery_results(s).true_cue   = true_cue_val(s);
        recovery_results(s).true_beta  = true_beta(s);
        recovery_results(s).true_alpha = true_alpha(s);
        recovery_results(s).true_tau   = true_tau(s);
        
        recovery_results(s).est_psi    = Ep.psi;
        recovery_results(s).est_cue    = Ep.cue_val;
        recovery_results(s).est_beta   = Ep.beta;
        recovery_results(s).est_alpha  = Ep.alpha;
        recovery_results(s).est_tau    = Ep.tau;
        recovery_results(s).FreeEnergy = F;
        
        fprintf('    [Sim %d] tau: %.2f->%.2f | psi: %.2f->%.2f | F: %.2f\n', ...
                s, true_tau(s), Ep.tau, true_psi(s), Ep.psi, F);
    catch ME
        fprintf('    [!] Error estimating sim %d: %s\n', s, ME.message);
        recovery_results(s).sim_id = s;
        recovery_results(s).true_psi   = true_psi(s);
        recovery_results(s).true_cue   = true_cue_val(s);
        recovery_results(s).true_beta  = true_beta(s);
        recovery_results(s).true_alpha = true_alpha(s);
        recovery_results(s).true_tau   = true_tau(s);
        
        recovery_results(s).est_psi    = NaN;
        recovery_results(s).est_cue    = NaN;
        recovery_results(s).est_beta   = NaN;
        recovery_results(s).est_alpha  = NaN;
        recovery_results(s).est_tau    = NaN;
        recovery_results(s).FreeEnergy = NaN;
    end
end

results_table = struct2table(recovery_results);
results_csv_file = [base_folder_path '03.results/recovery_posner_full.csv'];

if ~exist([base_folder_path '03.results/'], 'dir')
    mkdir([base_folder_path '03.results/']);
end

writetable(results_table, results_csv_file);
fprintf('\nRecovery complete! Results saved to: %s\n', results_csv_file);
