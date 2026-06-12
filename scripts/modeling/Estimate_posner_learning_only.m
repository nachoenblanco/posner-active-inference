function [Ep, Cp, F] = Estimate_posner_learning_only(DCM)
% Estimate_posner_learning_only
% Inverts the Posner POMDP using SPM's Newton-Gauss optimization.
% LEARNING ONLY MODEL: Estimates cue_validity, beta, alpha.
% Fixes psi (volatility) to 1.0. Does not fit RTs (no tau).

    pE.cue_val = log(0.8 / (1 - 0.8)); 
    pE.beta  = log(1.0);       
    pE.alpha = log(4.0);       
    
    pC.cue_val = 1/2;
    pC.beta  = 1/2; 
    pC.alpha = 1/2;
    
    M.L     = @posner_likelihood_learning; 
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
    
    Ep.cue_val = 1 / (1 + exp(-Ep.cue_val)); 
    Ep.beta  = exp(Ep.beta);
    Ep.alpha = exp(Ep.alpha);
end

function L = posner_likelihood_learning(P, M, U, Y)
    DCM = U;
    MDP = DCM.MDP;
    
    cue_val = 1 / (1 + exp(-P.cue_val));
    beta  = exp(P.beta);
    alpha = exp(P.alpha);
    
    p_spat = 0.80; 
    psi = 1.0; % FIXED VOLATILITY
    
    L = 0; 
    
    for i = 1:numel(MDP)
        MDP(i).A{1}(:, 1, 1) = [1 - p_spat; p_spat * cue_val; p_spat * (1-cue_val)];
        MDP(i).A{1}(:, 2, 1) = [1 - p_spat; p_spat * (1-cue_val); p_spat * cue_val];
        
        MDP(i).B{1}(:, :, 1) = spm_softmax(psi * eye(2));
        
        MDP(i).beta  = beta;
        MDP(i).alpha = alpha;
        
        emp_action = MDP(i).u(2, 2); 
        MDP(i).u = []; 
        
        mdp_solved = spm_MDP_VB_X(MDP(i));
        prob = mdp_solved.P(1, emp_action, 2);
        
        L_choice = log(prob * 0.98 + 0.02);
        L = L + L_choice;
    end
end
