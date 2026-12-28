#include <../include/mlp.hpp>
#include <algorithm>

int main(){
    size_t in_size, out_size, num_samples, max_epochs;
    double learn_rate, target_err, epochs, err, decay;
    std::cin >> in_size >> out_size >> num_samples
             >> learn_rate >> target_err >> max_epochs;
    
    cMatrix X(num_samples, in_size), Y(num_samples, out_size);
    cin >> X >> Y;
    Mlp net = Mlp::load("mlp_digit.bin");

    int cont = 0, cont_5 = 0;
    int acertos_bit[10] = {}, FP[10] = {}, FN[10] ={}, TN[10] = {}, TP[10] = {};
    cMatrix P = net.predict(X);
    for(int i = 0; i < X.rows(); i++){
        cMatrix c = P.getRow(i);

        //pega o elemento mais provavel de ser a saída 1
        int max_i = std::max_element(c[0], c[0] + c.cols()) - c[0];
        c.fill(0);
        c(max_i) = 1;
        cont += (c(max_i) == Y(i,max_i));

        for(int j = 0; j < Y.cols(); j++){
            acertos_bit[j] += (fabs(c(j) - Y(i, j)) < eps);
            TP[j] += (c(j) == 1 && Y(i, j) == 1);
            TN[j] += (c(j) == 0 && Y(i, j) == 0);
            FP[j] += (c(j) == 1 && Y(i, j) == 0);
            FN[j] += (c(j) == 0 && Y(i, j) == 1); 
        }
    }

    double precision[10], recall[10], specificity[10], npv[10];

    for(int j = 0; j < Y.cols(); j++){
        precision[j] = (double)TP[j] / (TP[j] + FP[j]);
        recall[j] = (double)TP[j] / (TP[j] + FN[j]);
        specificity[j] = (double)TN[j] / (TN[j] + FP[j]);
        npv[j] = (double)TN[j] / (TN[j] + FN[j]);
    }

    double acc = 100.0 * cont / X.rows();
    printf("Acuracia (todos os 10 bits certos): %lf\n", acc);

    printf("%-8s %-10s %-10s %-10s %-14s %-10s\n",
        "Digito", "Acuracia", "Precisao", "Recall", "Especificidade", "NPV");

    for(int j = 0; j < Y.cols(); j++){
        double acc_bit = 100.0 * acertos_bit[j] / X.rows();
        printf("%-8d %-10.2lf %-10.4lf %-10.4lf %-14.4lf %-10.4lf\n",
            j, acc_bit, precision[j], recall[j], specificity[j], npv[j]);
    }
     
    return 0;
}
