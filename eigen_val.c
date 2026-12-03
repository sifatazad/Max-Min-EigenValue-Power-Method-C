#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<stdbool.h>
#define Abs(x) ((x)>=0?(x):-(x))
#define max_iter 1e5

static int total_row(FILE *fp) {
    int n=0;
    char line[10000];
    while (fgets(line,10000,fp)!=NULL) {
        n++;
    }
    rewind(fp);
    return n;
}

static void lu_decomposition_without_file(double **matrix, double *soln, const int n) {
    for (int step=0; step<n-1; step++) {
        double col_max=Abs(matrix[step][step]);

        for (int i=step+1; i<n; i++) {
            if (Abs(matrix[i][step])>Abs(col_max)) {
                col_max=Abs(matrix[i][step]);
            }
        }

        if (col_max<1e-10) {
            printf("Singular Matrix. No unique Solution!\n");
            return;
        }

        if (Abs(matrix[step][step])!=col_max) {
            for (int i=step+1; i<n; i++) {
                if (col_max==Abs(matrix[i][step])) {
                    double *temp= malloc(sizeof(double)*(n+1));
                    if (!temp) {
                        return;
                    }

                    for (int it=0; it<n+1; it++) {
                        temp[it]=matrix[i][it];
                    }
                    for (int it=0; it<n+1; it++) {
                        matrix[i][it]=matrix[step][it];
                    }
                    for (int it=0; it<n+1; it++) {
                        matrix[step][it]=temp[it];
                    }
                    // pivoting done. now gaussian kora need
                    free(temp);
                    break;
                }
            }
        }

        // gaussian elimination here
        for (int i=step+1; i<n; i++) {
            double factor= matrix[i][step]/matrix[step][step];
            for(int j=step; j<n; j++) {
                if (j==step) {
                    matrix[i][j]= factor;
                }
                else {
                    matrix[i][j]+= -factor*matrix[step][j];
                }
            }
        }
    }

    if (Abs(matrix[n-1][n-1])<1e-10) {
        printf("Singular Matrix!\n");
        return;
    }

    double *y= malloc(sizeof(double)*n);
    if (!y) {
        return;
    }
    for (int i=0; i<n; i++) {
        y[i]=0;
    }

    for (int i=0; i<n; i++) {
        double s=0;
        for (int j=0; j<i; j++) {
            s+=matrix[i][j]*y[j];
        }
        y[i]=matrix[i][n]-s;
    }

    for (int i=0; i<n; i++) {
        soln[i]=0;
    }

    for (int i=n-1; i>=0; i--) {
        double s=0;
        for (int j=n-1; j>=i+1; j--) {
            s+=matrix[i][j]*soln[j];
        }
        soln[i]=(y[i]-s)/matrix[i][i];
    }

    free(y);
}

static void inverse_matrix_without_file(double **matrix, double **soln, const int n) {
    double **aug= malloc(sizeof(double*)*n);
    if (!aug) {
        return;
    }
    for (int i=0; i<n; i++) {
        aug[i]=malloc(sizeof(double)*(n+1));
        if (!aug[i]) {
            free(aug);
            return;
        }
    }

    for (int step=0; step<n; step++) {
        double *temp_soln= malloc(sizeof(double)*n);
        if (!temp_soln) {
            for (int i=0; i<n; i++) {
                free(aug[i]);
            }
            free(aug);
            return;
        }

        for (int i=0; i<n; i++) {
            for (int j=0; j<n; j++) {
                aug[i][j]=matrix[i][j];
            }
        }
        for (int i=0; i<n; i++) {
            if (i==step) {
                aug[i][n]=1;
            }
            else {
                aug[i][n]=0;
            }
        }

        lu_decomposition_without_file(aug,temp_soln,n);
        for (int i=0; i<n; i++) {
            soln[i][step]=temp_soln[i];
        }
        free(temp_soln);
    }

    for (int i=0; i<n; i++) {
        free(aug[i]);
    }
    free(aug);
}

static void mat_mul(double **A, double **B, double **ans,
    const int m, const int n, const int k) {
    for (int row=0; row<m; row++) {
        for (int i=0; i<k; i++) {
            double s=0;
            for (int col=0; col<n; col++) {
                s+=A[row][col]*B[col][i];
            }
            ans[row][i]=s;
        }
    }
}

static double max_eigenvalue(FILE *fp) {
    const int n= total_row(fp);

    double **A= malloc(sizeof(double*)*n);
    if (!A) {
        return NAN;
    }

    for (int i=0; i<n; i++) {
        A[i]= malloc(sizeof(double)*n);
        if (!A[i]) {
            free(A);
            return NAN;
        }
    }

    for (int i=0; i<n; i++) {
        for (int j=0; j<n; j++) {
            fscanf(fp,"%lf\t",&A[i][j]);
        }
    }
    rewind(fp);

    double **x= malloc(sizeof(double*)*n);
    if (!x) {
        for (int i=0; i<n; i++) {
            free(A[i]);
        }
        free(A);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        x[i]= malloc(sizeof(double));
        if (!x[i]) {
            for (int ii=0; ii<n; ii++) {
                free(A[ii]);
            }
            free(A);
            free(x);
            return NAN;
        }
    }

    for (int i=0; i<n; i++) {
        x[i][0]=1;
    }

    double **mul= malloc(sizeof(double*)*n);
    if (!mul) {
        for (int ii=0; ii<n; ii++) {
            free(A[ii]);
        }
        free(A);
        for (int i=0; i<n; i++) {
            free(x[i]);
        }
        free(x);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        mul[i]= malloc(sizeof(double));
        if (!mul[i]) {
            for (int ii=0; ii<n; ii++) {
                free(A[ii]);
            }
            free(A);
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            free(mul);
            return NAN;
        }
    }

    double lambda=1, error=100;
    bool done=false;
    int iter=0;

    while (error>1e-8) {
        mat_mul(A,x,mul,n,n,1);

        double mx= mul[0][0];
        for (int i=0; i<n; i++) {
            if (Abs(mx)<Abs(mul[i][0])) {
                mx= mul[i][0];
            }
        }

        double t_lambda= mx;
        if (done) {
            error= Abs(lambda-t_lambda);
        }
        else {
            done= true;
        }
        lambda= t_lambda;
        // printf("%.4lf\n",lambda);

        for (int i=0; i<n; i++) {
            mul[i][0]/=t_lambda;
            x[i][0]= mul[i][0];
        }
        iter++;
        if (iter==max_iter) {
            printf("Didn't converged! Power method fails.\n");
            for (int ii=0; ii<n; ii++) {
                free(A[ii]);
            }
            free(A);
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            for (int i=0; i<n; i++) {
                free(mul[i]);
            }
            free(mul);
            return NAN;
        }
    }

    // free
    for (int ii=0; ii<n; ii++) {
        free(A[ii]);
    }
    free(A);
    for (int ii=0; ii<n; ii++) {
        free(x[ii]);
    }
    free(x);
    for (int i=0; i<n; i++) {
        free(mul[i]);
    }
    free(mul);

    return lambda;
}

static double min_eigenvalue(FILE *fp) {
    const int n= total_row(fp);

    double **A= malloc(sizeof(double*)*n);
    if (!A) {
        return NAN;
    }

    for (int i=0; i<n; i++) {
        A[i]= malloc(sizeof(double)*n);
        if (!A[i]) {
            free(A);
            return NAN;
        }
    }

    for (int i=0; i<n; i++) {
        for (int j=0; j<n; j++) {
            fscanf(fp,"%lf\t",&A[i][j]);
        }
    }
    rewind(fp);

    double **inv_a= malloc(sizeof(double*)*n);
    if (!inv_a) {
        for (int i=0; i<n; i++) {
            free(A[i]);
        }
        free(A);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        inv_a[i]= malloc(sizeof(double)*n);
        if (!inv_a[i]) {
            free(inv_a);
            for (int ii=0; ii<n; ii++) {
                free(A[ii]);
            }
            free(A);
            return NAN;
        }
    }

    inverse_matrix_without_file(A,inv_a,n);

    for (int i=0; i<n; i++) {
        free(A[i]);
    }
    free(A);

    double **x= malloc(sizeof(double*)*n);
    if (!x) {
        for (int i=0; i<n; i++) {
            free(inv_a[i]);
        }
        free(inv_a);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        x[i]= malloc(sizeof(double));
        if (!x[i]) {
            for (int ii=0; ii<n; ii++) {
                free(inv_a[ii]);
            }
            free(inv_a);
            free(x);
            return NAN;
        }
    }

    for (int i=0; i<n; i++) {
        x[i][0]=1;
    }

    double **mul= malloc(sizeof(double*)*n);
    if (!mul) {
        for (int ii=0; ii<n; ii++) {
            free(inv_a[ii]);
        }
        free(inv_a);
        for (int i=0; i<n; i++) {
            free(x[i]);
        }
        free(x);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        mul[i]= malloc(sizeof(double));
        if (!mul[i]) {
            for (int ii=0; ii<n; ii++) {
                free(inv_a[ii]);
            }
            free(inv_a);
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            free(mul);
            return NAN;
        }
    }

    double lambda=1, error=100;
    bool done=false;
    int iter=0;

    while (error>1e-8) {
        mat_mul(inv_a,x,mul,n,n,1);

        double mx= mul[0][0];
        for (int i=0; i<n; i++) {
            if (Abs(mx)<Abs(mul[i][0])) {
                mx= mul[i][0];
            }
        }

        double t_lambda= mx;
        if (done) {
            error= Abs(lambda-t_lambda);
        }
        else {
            done= true;
        }
        lambda= t_lambda;
        // printf("%.4lf\n",lambda);

        for (int i=0; i<n; i++) {
            mul[i][0]/=t_lambda;
            x[i][0]= mul[i][0];
        }

        iter++;
        if (iter==max_iter) {
            printf("Didn't converged! Power method fails.\n");
            for (int ii=0; ii<n; ii++) {
                free(inv_a[ii]);
            }
            free(inv_a);
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            for (int i=0; i<n; i++) {
                free(mul[i]);
            }
            free(mul);
            return NAN;
        }
    }

    // free
    for (int ii=0; ii<n; ii++) {
        free(inv_a[ii]);
    }
    free(inv_a);
    for (int ii=0; ii<n; ii++) {
        free(x[ii]);
    }
    free(x);
    for (int i=0; i<n; i++) {
        free(mul[i]);
    }
    free(mul);

    return 1/lambda;
}

static double max_eigenvalue_without_file(double **A, const int n) {
    double **x= malloc(sizeof(double*)*n);
    if (!x) {
        return NAN;
    }

    for (int i=0; i<n; i++) {
        x[i]= malloc(sizeof(double));
        if (!x[i]) {
            return NAN;
        }
    }

    for (int i=0; i<n; i++) {
        x[i][0]=1;
    }

    double **mul= malloc(sizeof(double*)*n);
    if (!mul) {
        for (int i=0; i<n; i++) {
            free(x[i]);
        }
        free(x);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        mul[i]= malloc(sizeof(double));
        if (!mul[i]) {
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            free(mul);
            return NAN;
        }
    }

    double lambda=1, error=100;
    bool done=false;
    int iter=0;

    while (error>1e-8) {
        mat_mul(A,x,mul,n,n,1);

        double mx= mul[0][0];
        for (int i=0; i<n; i++) {
            if (Abs(mx)<Abs(mul[i][0])) {
                mx= mul[i][0];
            }
        }

        double t_lambda= mx;
        if (done) {
            error= Abs(lambda-t_lambda);
        }
        else {
            done= true;
        }
        lambda= t_lambda;
        // printf("%.4lf\n",lambda);

        for (int i=0; i<n; i++) {
            mul[i][0]/=t_lambda;
            x[i][0]= mul[i][0];
        }

        iter++;
        if (iter==max_iter) {
            printf("Didn't converged! Power method fails.\n");
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            for (int i=0; i<n; i++) {
                free(mul[i]);
            }
            free(mul);
            return NAN;
        }
    }

    // free
    for (int ii=0; ii<n; ii++) {
        free(x[ii]);
    }
    free(x);
    for (int i=0; i<n; i++) {
        free(mul[i]);
    }
    free(mul);

    return lambda;
}

static double min_eigenvalue_without_file(double **A, const int n) {
    double **x= malloc(sizeof(double*)*n);
    if (!x) {
        return NAN;
    }

    for (int i=0; i<n; i++) {
        x[i]= malloc(sizeof(double));
        if (!x[i]) {
            return NAN;
        }
    }

    for (int i=0; i<n; i++) {
        x[i][0]=1;
    }

    double **mul= malloc(sizeof(double*)*n);
    if (!mul) {
        for (int i=0; i<n; i++) {
            free(x[i]);
        }
        free(x);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        mul[i]= malloc(sizeof(double));
        if (!mul[i]) {
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            free(mul);
            return NAN;
        }
    }

    double **inv_a= malloc(sizeof(double*)*n);
    if (!inv_a) {
        for (int ii=0; ii<n; ii++) {
            free(x[ii]);
        }
        free(x);
        for (int i=0; i<n; i++) {
            free(mul[i]);
        }
        free(mul);
        return NAN;
    }

    for (int i=0; i<n; i++) {
        inv_a[i]= malloc(sizeof(double)*n);
        if (!inv_a[i]) {
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            for (int ii=0; ii<n; ii++) {
                free(mul[ii]);
            }
            free(mul);
            free(inv_a);
            return NAN;
        }
    }

    inverse_matrix_without_file(A,inv_a,n);

    double lambda=1, error=100;
    bool done=false;
    int iter=0;

    while (error>1e-8) {
        mat_mul(inv_a,x,mul,n,n,1);

        double mx= mul[0][0];
        for (int i=0; i<n; i++) {
            if (Abs(mx)<Abs(mul[i][0])) {
                mx= mul[i][0];
            }
        }

        double t_lambda= mx;
        if (done) {
            error= Abs(lambda-t_lambda);
        }
        else {
            done= true;
        }
        lambda= t_lambda;
        // printf("%.4lf\n",lambda);

        for (int i=0; i<n; i++) {
            mul[i][0]/=t_lambda;
            x[i][0]= mul[i][0];
        }

        iter++;
        if (iter==max_iter) {
            printf("Didn't converged! Power method fails.\n");
            for (int ii=0; ii<n; ii++) {
                free(x[ii]);
            }
            free(x);
            for (int ii=0; ii<n; ii++) {
                free(mul[ii]);
            }
            free(mul);
            for (int i=0; i<n; i++) {
                free(inv_a[i]);
            }
            free(inv_a);
            return NAN;
        }
    }

    // free
    for (int ii=0; ii<n; ii++) {
        free(x[ii]);
    }
    free(x);
    for (int i=0; i<n; i++) {
        free(mul[i]);
    }
    free(mul);
    for (int i=0; i<n; i++) {
        free(inv_a[i]);
    }
    free(inv_a);

    return 1/lambda;
}

int main() {
    const int n=3;
    const double a[3][3]={
        {1,5,7},
        {2,7,9},
        {4,3,1}
    };

    double **A= malloc(sizeof(double*)*n);
    if (!A) {
        return 1;
    }

    for (int i=0; i<n; i++) {
        A[i]= malloc(sizeof(double)*n);
        if (!A[i]) {
            free(A);
            return 1;
        }
    }

    for (int i=0; i<n ;i++) {
        for (int j=0; j<n; j++) {
            A[i][j]= a[i][j];
        }
    }

    printf("%.10lf\n",max_eigenvalue_without_file(A,n));
    printf("%.10lf\n",min_eigenvalue_without_file(A,n));

    FILE *fp= fopen("C:/Users/Rifat/Downloads/matrix_50x50_converge.txt","r");
    if (!fp) {
        for (int i=0; i<n; i++) {
            free(A[i]);
        }
        free(A);
        return 1;
    }

    printf("%.10lf\n",max_eigenvalue(fp));
    printf("%.10lf\n",min_eigenvalue(fp));

    for (int i=0; i<n; i++) {
        free(A[i]);
    }
    free(A);
    fclose(fp);
}