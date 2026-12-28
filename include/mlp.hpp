#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <cstddef>
#include <cstdlib>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include "../include/cMatrixpp.hpp"
#include "../include/utils.h"

using namespace std;

#define eps 1e-8
typedef double (*ActivateFn)(double);
typedef double (*LossFn)(double target, double out);
typedef enum{CONVERGED, MAX_EPOCHS_REACHED, NULL_POINTER}train_status;
typedef enum{ACT_SIGMOID, ACT_RELU, ACT_LINEAR, ACT_TANH, ACT_SOFTMAX}actfn_t;

static inline double dtanh(double x){
    double t = tanh(x);
    return 1.0 - t*t;
}
static inline double sigmoid(double x){return 1.0/(1 + exp(-x));}
static inline double dsigmoid(double x){double s = sigmoid(x);return s*(1 - s);}
static inline double ReLU(double x){return x * (x > 0);}
static inline double dReLU(double x){return x > 0;}
static inline double Linear(double x){return x;}
static inline double dLinear(double x) {return 1;}

static inline double binary_cross_entropy(double target, double y) {
    return -(target * log(y + eps) + (1 - target) * log(1 - y + eps));
}


const ActivateFn act[][2] = {
    {sigmoid, dsigmoid},
    {ReLU, dReLU},
    {Linear, dLinear},
    {tanh, dtanh},
    {nullptr, nullptr}   // softmax usa a linha inteira: tratado à parte
};

double step(double v){
    return (v > 0);
}

double abs_loss(double target , double y){
    return abs(target - y);
}

double square_loss(double target , double y){
    return (target - y) * (target - y) / 2.0;
}

// softmax por linha (uma amostra por linha); subtrair o máximo evita overflow no exp
static cMatrix softmax(const cMatrix& V){
    cMatrix Y(V.rows(), V.cols());
    for(size_t i = 0; i < V.rows(); i++){
        double mx = V(i, 0), soma = 0;
        for(size_t j = 1; j < V.cols(); j++) mx = std::max(mx, V(i, j));
        for(size_t j = 0; j < V.cols(); j++) soma += Y(i, j) = exp(V(i, j) - mx);
        for(size_t j = 0; j < V.cols(); j++) Y(i, j) /= soma;
    }
    return Y;
}

static inline double cross_entropy(double target, double y){
    return -target * log(y + eps);
}

class Dataset{
private:
public:
    cMatrix X, //num_samples x in_size
            T;  //num_samples x out_size
    cmatrix_error err; 
    Dataset(cMatrix X, cMatrix T):
        X(X),
        T(T),
        err(CMATRIX_OK)
    {
        if(X.rows() != T.rows()){
            std::cerr << "Dataset: X tem " << X.rows() << " amostras e T tem "
                      << T.rows() << "\n";
            err = CMATRIX_DIMENSION_MISMATCH;
            this->X = cMatrix();
            this->T = cMatrix();
        }
    }

    size_t num_samples() const{ return X.rows();}
    size_t in_size() const{return X.cols();}
    size_t out_size() const{return T.cols();}
    bool valid() const{return err == CMATRIX_OK;}


};

struct TrainParams{
    LossFn lossfn = square_loss;
    size_t max_epochs = 1000;
    double learn_rate = 0.1;
    double target_err = 0.0;
    double decay = 0.0;
    double momentum = 0.0;
    double tol = 1e-5;
    size_t seed = 69;
    size_t patience = 100;
    double *err = NULL;
    double* epochs = NULL;
};

class Perceptron{
private:
public:
    const size_t in_size, out_size;
    ActivateFn actfn, dactfn;
    actfn_t type;
    cMatrix W,      // pesos
            b,      // bias
            X_in,   // entrada da camada
            V,      // pre ativação
            vW,     // velocidade acumulada dos pesos (momentum)
            vb;     // velocidade acumulada do bias (momentum)

    Perceptron(size_t input_size, size_t output_size, actfn_t actfn):
        in_size(input_size),
        out_size(output_size),
        W(input_size, output_size),
        b(output_size, 1),
        vW(input_size, output_size),   // começa zerado
        vb(output_size, 1)             // começa zerado
    {
        double limit = 1.0 / sqrt((double)input_size);   // inicialização escalada por fan_in
        this->actfn = act[actfn][0];
        this->dactfn = act[actfn][1];
        this->type = actfn;
    }

    train_status train(
        const Dataset& ds,
        const TrainParams& p = TrainParams()
    ){
        double epoch_err = 0, last_err = INFINITY;
        train_status stts = MAX_EPOCHS_REACHED;
        cMatrix one(ds.X.rows(), 1); one.fill(1);
        cMatrix Y(ds.num_samples(), ds.out_size());
        size_t N = Y.rows() * Y.cols(), k = 0, patience_cont = 0;
        
        for(k = 0; k < p.max_epochs; k++){
            Y = (ds.X * W + one * ~b).apply([this](double x){return actfn(x);});
            cMatrix E = ds.T - Y;

            epoch_err = 0;
            for(size_t i = 0; i < N; i++) epoch_err += p.lossfn(ds.T(i), Y(i));
            epoch_err /= N;

            if(epoch_err <= p.target_err) {stts = CONVERGED; break;}

            if(fabs(epoch_err - last_err) < p.tol){
                if(++patience_cont >= p.patience){stts = CONVERGED; break;}
            }else{
                patience_cont = 0;
            }
            last_err = epoch_err;

            double eta = p.learn_rate / (1 + p.decay * k);
            vW = p.momentum * vW + ~ds.X * E;
            vb = p.momentum * vb + ~E * one;
            W += eta * vW;
            b += eta * vb;
        }
        if(p.err) *p.err = epoch_err;
        if(p.epochs) *p.epochs = (stts == CONVERGED) ? k + 1 : k;

        return stts;
    }

    Matrix<double> predict(const Matrix<double>& X) const{
        if(X.cols() != W.rows()){
            std::cerr << "predict: a entrada deve ter " << W.rows() << " colunas\n";
            return cMatrix();
        }
        cMatrix one(X.rows(), 1); one.fill(1);
        cMatrix Z = X*W + one*~b;
        return type == ACT_SOFTMAX ? softmax(Z) : Z.apply(actfn);
    }

    Matrix<double> forward(const cMatrix& X){
        X_in = X;
        cMatrix one(X.rows(), 1); one.fill(1);
        V = X * W + one * ~b;
        return type == ACT_SOFTMAX ? softmax(V) : V.apply(actfn);
    }

    Matrix<double> backward(const cMatrix& D, double learn_rate, double momentum){
        // softmax + entropia cruzada: o delta já é Y - T
        cMatrix d = type == ACT_SOFTMAX ? D : D % V.apply(dactfn); //delta ou gradiente local
        cMatrix dX = d * ~W; //delta que vai para a camada anterior
        cMatrix one(X_in.rows(), 1); one.fill(1);

        size_t n = X_in.rows();
        cMatrix dW = (~X_in * d) / n;
        cMatrix db = (~d * one) / n;

        vW = momentum * vW + learn_rate * dW;    
        vb = momentum * vb + learn_rate * db;

        W -= vW;
        b -= vb;
        return dX;
    }

    void print_funct() const {
        for(size_t j = 0; j < W.cols(); j++){
        std::cout << "v" << j << " =";
        bool printed = false;
        for(size_t i = 0; i <= W.rows(); i++){
            double w = (i == 0) ? b(j) : W(i - 1, j);
            if(fabs(w) < eps) continue;
            printed = true;
            if(i != 0){
                if(fabs(w - 1.0) < eps) std::cout << " + x" << i;
                else if(fabs(w + 1.0) < eps) std::cout << " - x" << i;
                else if(w > 0) std::cout << " + " << w << "*x" << i;
                else std::cout << " - " << fabs(w) << "*x" << i;
            }else{
                std::cout << " " << w;
            }
        }
        if(!printed) std::cout << " 0";
            std::cout << '\n';
        }
    }

    void save(FILE* f) const {
        for(size_t i = 0; i < in_size; i++)
            for(size_t j = 0; j < out_size; j++) {
                double w = W(i, j);
                fwrite(&w, sizeof(double), 1, f);
            }

        for(size_t j = 0; j < out_size; j++) {
            double bb = b(j);
            fwrite(&bb, sizeof(double), 1, f);
        }
    }

    static Perceptron load(FILE* f, size_t in_size, size_t out_size, actfn_t act_type) {
        Perceptron p(in_size, out_size, act_type);
        for(size_t i = 0; i < in_size; i++)
            for(size_t j = 0; j < out_size; j++) {
                double w;
                fread(&w, sizeof(double), 1, f);
                p.W(i, j) = w;
            }

        for(size_t j = 0; j < out_size; j++) {
            double bb;
            fread(&bb, sizeof(double), 1, f);
            p.b(j) = bb;
        }
        return p;
    }
};

class Mlp{
public:
    vector<Perceptron> layers;
    
    Mlp(vector<size_t>& sizes, actfn_t hidden_act, actfn_t output_act){
        for(size_t i = 0; i < sizes.size() - 1; i++){
            bool is_last = (i + 1 == sizes.size() - 1) ;
            layers.push_back(Perceptron(sizes[i], sizes[i + 1], is_last ? output_act : hidden_act));
        }

    }

    Mlp(vector<Perceptron>&& ls): layers(std::move(ls)) {}

    void save(const char* filename, actfn_t hidden_act, actfn_t output_act) const {
        FILE* f = fopen(filename, "wb");
        if(!f){ perror("save_mlp"); return; }

        size_t num_layers = layers.size();
        fwrite(&num_layers, sizeof(size_t), 1, f);

        // sizes = in_size da 1a camada + out_size de cada camada
        size_t in0 = layers[0].in_size;
        fwrite(&in0, sizeof(size_t), 1, f);
        for(size_t i = 0; i < num_layers; i++){
            size_t out = layers[i].out_size;
            fwrite(&out, sizeof(size_t), 1, f);
        }

        fwrite(&hidden_act, sizeof(actfn_t), 1, f);
        fwrite(&output_act, sizeof(actfn_t), 1, f);

        for(size_t i = 0; i < num_layers; i++)
            layers[i].save(f);

        fclose(f);
    }

    static Mlp load(const char* filename) {
        FILE* f = fopen(filename, "rb");
        if(!f){ perror("load_mlp"); exit(1); }

        size_t num_layers;
        fread(&num_layers, sizeof(size_t), 1, f);

        std::vector<size_t> sizes(num_layers + 1);
        for(size_t i = 0; i < num_layers + 1; i++)
            fread(&sizes[i], sizeof(size_t), 1, f);

        actfn_t hidden_act, output_act;
        fread(&hidden_act, sizeof(actfn_t), 1, f);
        fread(&output_act, sizeof(actfn_t), 1, f);

        vector<Perceptron> ls;
        for(size_t i = 0; i < num_layers; i++){
            bool is_last = (i + 1 == num_layers);
            ls.push_back(Perceptron::load(f, sizes[i], sizes[i + 1], is_last ? output_act : hidden_act));
        }

        fclose(f);
        return Mlp(std::move(ls));
    }

    cMatrix forward(const cMatrix& X){
        cMatrix out = X;
        for(auto &l : layers){out = l.forward(out);}
        return out;
    }

    void backward(cMatrix& Y, const cMatrix& T, double learn_rate, double momentum){
        cMatrix d = Y - T;
        for(int i = layers.size() - 1; i >= 0; i--){
            d = layers[i].backward(d, learn_rate, momentum);
        }
    }
    
    train_status train(
        const Dataset& ds,
        const TrainParams& p = TrainParams()
    ){
        size_t N = ds.T.rows() * ds.T.cols();
        double epoch_err = 0;
        train_status stts = MAX_EPOCHS_REACHED;
        size_t k;

        for(int i = 0; i < layers.size(); i++) {
            double lim = layers[0].actfn == ReLU ? sqrt(2.0/layers[i].in_size) : 1.0/sqrt(layers[i].in_size);
            layers[i].W.fill_rand(-lim, lim, p.seed);
        }

        for(k = 0; k < p.max_epochs; k++){
            cMatrix Y = forward(ds.X);              // guarda X_in/V em cada camada

            epoch_err = 0;
            for(size_t i = 0; i < N; i++) epoch_err += p.lossfn(ds.T(i), Y(i));
            epoch_err /= N;

            if(epoch_err < p.target_err){ stts = CONVERGED; break; }
            
            double eta = p.learn_rate / (1 + p.decay * k);
            backward(Y, ds.T, eta, p.momentum);// usa os caches, atualiza W/b de cada camada

            printf("Erro epoca %zu: %lf\n", k + 1, epoch_err);
        }

        if(p.err) *p.err = epoch_err;
        if(p.epochs) *p.epochs = stts == CONVERGED ? k + 1 : k;

        return stts;
    }

    
    cMatrix predict(const cMatrix& X){
        cMatrix out = X;
        for(auto &l : layers){out = l.predict(out);}
        return out;
    }

};


