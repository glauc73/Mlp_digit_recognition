#include <../include/mlp.hpp>

int main(){
    size_t in_size, out_size, num_samples, max_epochs;
    double learn_rate, target_err, epochs, err, decay;
    std::cin >> in_size >> out_size >> num_samples
             >> learn_rate >> target_err >> max_epochs;
    
    cMatrix X(num_samples, in_size), Y(num_samples, out_size);
    cin >> X >> Y;
    Dataset ds(X, Y);
    
    vector<size_t> sizes = {in_size, 256, out_size};
    Mlp net(sizes, ACT_RELU, ACT_SOFTMAX);
    train_status stts = net.train(ds, {
        .lossfn = cross_entropy,
        .max_epochs = max_epochs,
        .learn_rate = learn_rate,
        .target_err = target_err,
        .decay = 0.00001,
        .tol = 0.0001,
        .seed = 69,
        .patience = 20,
        .err = &err,
        .epochs = &epochs,
    });
    cout << "convergiu em: " << epochs << "epocas" << endl;
    cout << "Erro medio: " << err << endl;

    net.save("mlp_digit.bin", ACT_RELU, ACT_SOFTMAX);
    return 0;
}
