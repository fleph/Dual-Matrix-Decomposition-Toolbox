function [Q, R] = rdqrcp(A, k)
%RDQRCP  Randomized dual QR with column pivoting (Algorithm 6).
%   A = As + Ai*ε, ε^2 = 0.  Uses a rank-k randomized QRCP on As.
%
% Input:
%   A(:,:,1) = As ∈ R^{m×n}     (primal/standard part)
%   A(:,:,2) = Ai ∈ R^{m×n}     (dual part)
%   k        = target rank (k <= min(m,n))
%
% Output (thin/randomized form):
%   Q(:,:,1) = Qs ∈ R^{m×k},  Q(:,:,2) = Qi ∈ R^{m×k}
%   R(:,:,1) = Rs ∈ R^{k×n},  R(:,:,2) = Ri ∈ R^{k×n}
%
% Satisfies up to O(ε):  As*Ps + Ai*Ps*ε ≈ (Qs + Qi*ε) * (Rs + Ri*ε),
% where Ps is the column permutation from the randomized QRCP on As.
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


    % ---------------- checks ----------------
    if ndims(A) ~= 3 || size(A,3) ~= 2
        error('rdqrcp:badInput','A must be m-by-n-by-2 with As=A(:,:,1), Ai=A(:,:,2).');
    end
    [m,n,~] = size(A);
    if ~(isscalar(k) && k>=1 && k<=min(m,n))
        error('rdqrcp:badRank','k must be an integer with 1 <= k <= min(m,n).');
    end

    As = A(:,:,1);
    Ai = A(:,:,2);

    % -------- Step 1: randomized QRCP on As (your rqrcp) --------
    % Expect: Qs (m×k), Rs (k×n), Pert (n×n, permutation)
    [Qs, Rs, Pert] = rqrcp(As, k);

    Q = zeros(m, k, 2, 'like', As);
    R = zeros(k, n, 2, 'like', As);
    Q(:,:,1) = Qs;     R(:,:,1) = Rs;

    % -------- Step 2–3: prepare P and B (k×k / k×n) ----------
    P = zeros(k, k, 'like', As);
    B = Qs.' * Ai * Pert;               % k×n

    tol = 10*eps(norm(Rs,'fro'));

    % -------- Steps 4–9: build P (k×k) column by column --------
    kk = k;  
    for i = 1 : kk-1
        % temp = B(i+1:kk, i) - P(i+1:kk,1:i-1) * Rs(1:i-1, i)
        temp = B(i+1:kk, i);
        if i > 1
            temp = temp - P(i+1:kk, 1:i-1) * Rs(1:i-1, i);
        end

        piv = Rs(i,i);
        if abs(piv) < tol
            P(i+1:kk, i) = 0;
        else
            P(i+1:kk, i) = temp / piv;     
        end

        
        P(i, i+1:kk) = -P(i+1:kk, i).';
    end

    % -------- Step 11: Ri = B - P*Rs (take first k rows) --------
    
    Ri = B(1:kk, :) - P * Rs;

    % -------- Step 10: Qi = (I - QsQs^T) Ai Ps Rs^† + Qs P --------
    Rs_dag = pinv(Rs);                  % n×k
    Y      = (Ai * Pert) * Rs_dag;      % m×k
    Qi     = Y - Qs * (Qs.' * Y) + Qs * P;  % m×k

    % -------- pack outputs --------
    Q(:,:,2) = Qi;
    R(:,:,2) = Ri;
end


% function [Q,R] = rdqrcp(A,k)
% [Q(:,:,1),R(:,:,1),Pert] = rqrcp(A(:,:,1),k);
% P = zeros(k,k);
% 
% %construct P by R(:,:,2) = Q(:,:,1)'*A(:,:,2)-P*R(:,:,1)
% B = Q(:,:,1)'*A(:,:,2)*Pert;
% 
% for step = 1:k-1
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
% 
% Q(:,:,2) = A(:,:,2)*Pert*pinv(R(:,:,1))+ Q(:,:,1)*(P-B*pinv(R(:,:,1)));
% 
% end
% 
% %norm(A(:,:,2)-Q(:,:,1)*R(:,:,2)-Q(:,:,2)*R(:,:,1))