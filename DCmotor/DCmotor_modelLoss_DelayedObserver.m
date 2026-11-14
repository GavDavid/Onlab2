function [loss, gradients, physicsLoss, dataLoss] = ...
    DCmotor_modelLoss_DelayedObserver(net, xInput, yData, dt,...
    R, L, J, b, Kt, Ke, U,...
    lambdaPhysics, lambdaData)

    %% Prediction and Derivatives
    x = forward(net, xInput);
    dxdt = (x - [zeros(3, 4), x(:, 1:end-4)]) / (4 * dt);
     
    %% Physics loss
    iPred = x(1, 1:end);
    omegaPred = x(2, 1:end);
    loadTorquePred = x(3, 1:end);

    U_scale = max(abs(extractdata(U)));
    M_scale = Kt * max(abs(extractdata(yData(1, :))));
    y_scale = max(abs(extractdata(yData)), [], 2);

    resI = (L * dxdt(1, :) - (U - R * iPred - Ke * omegaPred)) / U_scale;
    resOmega = (J * dxdt(2, :) - (Kt * iPred - b * omegaPred - loadTorquePred)) / M_scale;

    physicsLoss = mean(resI.^2 + resOmega.^2);
    
    %% Data loss
    dataLoss = mean(((x(1:2, :) - yData) ./ y_scale).^2, "all");

    %% Total Loss
    loss = lambdaPhysics * physicsLoss + lambdaData * dataLoss;
    
    %% Gradients
    [gradients] = dlgradient(loss, net.Learnables);
end
