function [Ep, Cp, F] = Estimate_posner_split_tau(DCM)
% Estimate_posner_split_tau
% Inverts the Posner POMDP using SPM's Newton-Gauss optimization.
% SPLIT TAU MODEL: Estimates a different tau for Valid and Invalid trials.

    % 1. Prior expectations (pE) and covariances (pC)
    pE.psi   = log(1.0);       
    pE.cue_val = log(0.8 / (1 - 0.8)); 
    pE.beta  = log(1.0);       
    pE.alpha = log(4.0);       
    pE.tau_valid   = log(4.0); % Time constant for valid trials
    pE.tau_invalid = log(4.0); % Time constant for invalid trials
    
    pC.psi   = 1/2; 
    pC.cue_val = 1/2;
    pC.beta  = 1/2; 
    pC.alpha = 1/2;
    pC.tau_valid   = 1/2;
    pC.tau_invalid = 1/2;
    
    M.L     = @posner_likelihood_split_tau; 
    M.pE    = pE;
    M.pC    = pC;
    M.hE    = 0;
    M.hC    = 0;
    
    U = DCM;
    Y = []; 
    
    try
        [Ep, Cp, Eh, F] = spm_nlsi_Newton(M, U, Y);
    catch
        [Ep, Cp, F] = spm_nlsi_Newton(M, U, Y);
    end
    
    Ep.psi     = exp(Ep.psi);
    Ep.cue_val = 1 / (1 + exp(-Ep.cue_val)); 
    Ep.beta  = exp(Ep.beta);
    Ep.alpha = exp(Ep.alpha);
    Ep.tau_valid   = exp(Ep.tau_valid);
    Ep.tau_invalid = exp(Ep.tau_invalid);
end

function L = posner_likelihood_split_tau(P, M, U, Y)
    DCM = U;
    MDP = DCM.MDP;
    
    psi     = exp(P.psi);
    cue_val = 1 / (1 + exp(-P.cue_val));
    beta  = exp(P.beta);
    alpha = exp(P.alpha);
    tau_valid   = exp(P.tau_valid);
    tau_invalid = exp(P.tau_invalid);
    
    p_spat = 0.80; 
    L = 0; 
    
    for i = 1:numel(MDP)
        % Identify trial condition based on observations
        % o(1,1) -> Cue: 2=L, 3=R, 1=None
        % o(2,2) -> Target: 2=L, 3=R
        cue_obs = MDP(i).o(1, 1);
        targ_obs = MDP(i).o(2, 2);
        
        is_valid = false;
        if (cue_obs == 2 && targ_obs == 2) || (cue_obs == 3 && targ_obs == 3)
            is_valid = true;
        end
        % Note: If cue_obs == 1 (alert), we will use tau_invalid or we can create a third tau.
        % To keep it simple, we treat 'alert' (no spatial cue) as effectively 'invalid' 
        % or we can just apply tau_valid since it's not a spatial cost. Let's use tau_invalid 
        % as a proxy for "non-valid spatial expectation".
        
        if is_valid
            current_tau = tau_valid;
        else
            current_tau = tau_invalid;
        end

        MDP(i).A{1}(:, 1, 1) = [1 - p_spat; p_spat * cue_val; p_spat * (1-cue_val)];
        MDP(i).A{1}(:, 2, 1) = [1 - p_spat; p_spat * (1-cue_val); p_spat * cue_val];
        
        MDP(i).B{1}(:, :, 1) = spm_softmax(psi * eye(2));
        
        MDP(i).beta  = beta;
        MDP(i).alpha = alpha;
        MDP(i).tau   = current_tau;
        
        emp_action = MDP(i).u(2, 2); 
        MDP(i).u = []; 
        
        mdp_solved = spm_MDP_VB_X(MDP(i));
        prob = mdp_solved.P(1, emp_action, 2);
        
        L_choice = log(prob * 0.98 + 0.02);
        L = L + L_choice;
        
        % Score RT
        if isfield(MDP(i), 'rt') && ~isnan(MDP(i).rt)
            emp_rt_s = MDP(i).rt;
            sim_rt = sum(mdp_solved.rt(:));
            predicted_rt_s = (sim_rt * current_tau) + 0.150; 
            
            L_RT = log(normpdf(emp_rt_s, predicted_rt_s, 0.050) + eps);
            L = L + L_RT;
        end
    end
end
