function [Q, R, pert] = dqrcp(A)
%DQRCP  QR decomposition of a dual matrix with column pivoting
%        A = As + Ai*ε,  ε^2 = 0.
%
% Input:
%   A(:,:,1) = As ∈ R^{m×n}   (standard/primal part)
%   A(:,:,2) = Ai ∈ R^{m×n}   (dual part)
%
% Output:
%   Q(:,:,1) = Qs ∈ R^{m×m},  Q(:,:,2) = Qi ∈ R^{m×m}
%   R(:,:,1) = Rs ∈ R^{m×n},  R(:,:,2) = Ri ∈ R^{m×n}
%   pert     = Ps ∈ R^{n×n}   (column permutation matrix)
%
% Satisfies:  As*Ps + Ai*Ps*ε = (Qs+Qi*ε) * (Rs+Ri*ε)
%
%
%   If you're using this code, please cite the papers:
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR decomposition of dual matrices and its application",
%   Applied Mathematics Letters, 2024, 156: 109144.
%
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR Decomposition of Dual Matrices and its Application to Traveling
%   Wave Identification in the Brain",
%   arXiv preprint arXiv:2404.13525, 2024.
%
%   Written by Renjie Xu


    % ----- Step 1: QR with column pivoting on As -----
    [Q(:,:,1), R(:,:,1), pert] = qr(A(:,:,1));      % full QR so Q is m×m
    [m, n, ~] = size(A);

    % Prealloc dual slices
    Q(:,:,2) = zeros(m, m, 'like', A(:,:,1));
    R(:,:,2) = zeros(m, n, 'like', A(:,:,1));

    % ----- Step 2: init -----
    P = zeros(m, m, 'like', A(:,:,1));
    B = Q(:,:,1).' * A(:,:,2) * pert;               % B = Qs^T * Ai * Ps

    K   = min(rank(R(:,:,1)), n);
    tol = 10*eps(norm(R(:,:,1), 'fro'));

    % ----- Steps 3–8: build P column by column -----
    iters = min(m-1, K);                             
    for step = 1:iters
        % temp = B(i+1:m,i) - sum_{t=1}^{i-1} Rs(t,i)*P(i+1:m,t)
        temp = B(step+1:m, step);
        if step > 1
            temp = temp - P(step+1:m, 1:step-1) * R(1:step-1, step, 1);
        end

        piv = R(step, step, 1);
        if abs(piv) < tol
            P(step+1:m, step) = 0;
        else
            P(step+1:m, step) = temp / piv;          
        end

        % P(i, i+1:m) = -P(i+1:m, i)^T
        P(step, step+1:m) = -P(step+1:m, step).';
    end

    % ----- Steps 9–10: Qi, Ri -----
    Q(:,:,2) = Q(:,:,1) * P;                         % Qi = Qs*P
    R(:,:,2) = B - P * R(:,:,1);                     % Ri = B - P*Rs
end
% 
% function [Q,R,pert] = dqrcp(A)
% [Q(:,:,1),R(:,:,1),pert] = qr(A(:,:,1));
% [m,n,~] = size(A);
% P = zeros(m,m);
% 
% %construct P by R(:,:,2) = Q(:,:,1)'*A(:,:,2)-P*R(:,:,1)
% B = Q(:,:,1)'*A(:,:,2)*pert;
% iter = min(m-1,n);
% for step = 1:iter
%     temp = B(step+1:end,step);
%     if step > 1
%         for i = 1:step-1
%             temp = temp - R(i,step,1)*P(step+1:end,i);
%         end
%     end
%     P(step+1:end,step) = temp/R(step,step,1);
%     P(step,step+1:end) = -P(step+1:end,step)';
% %     P(2:end,1) = B(2:end,1)/R(1,1,1);
% %     P(3:end,2) = (B(3:end,2)-R(1,2,1)*P(3:end,1))/R(2,2,1);
% %     P(4:end,3) = (B(4:end,3)-R(1,3,1)*P(4:end,1)-R(2,3,1)*P(4:end,2))/R(3,3,1);  
% end
% 
% %construct R(:,:,2),Q(:,:,2)
% R(:,:,2) = B-P*R(:,:,1);
% Q(:,:,2) = Q(:,:,1)*P;
% 
% end
% 
% %norm(A(:,:,2)*pert-Q(:,:,1)*R(:,:,2)-Q(:,:,2)*R(:,:,1))
