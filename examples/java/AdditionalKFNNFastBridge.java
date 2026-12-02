import java.io.*;
import java.lang.reflect.*;
import java.nio.*;
import java.util.*;
import ceka.KFNN.Kalman;
import ceka.KFNN.Mdistance;
import ceka.core.*;
import weka.core.Utils;
import weka.core.matrix.Matrix;

/** Exact author state and Weka ranking; distance multiplication lives in BLAS. */
public final class AdditionalKFNNFastBridge {
    static final class Loaded { Dataset dataset; ArrayList<String> ids; int missing; }

    @SuppressWarnings("unchecked")
    static Loaded load(String features, String objects, String classes, String votes) throws Exception {
        Class<?> wrapper = Class.forName("AdditionalKFNNPrediction");
        Method lines = wrapper.getDeclaredMethod("lines", String.class); lines.setAccessible(true);
        ArrayList<String> ids = (ArrayList<String>) lines.invoke(null, objects);
        ArrayList<String> categories = (ArrayList<String>) lines.invoke(null, classes);
        Method featureMethod = wrapper.getDeclaredMethod("features", String.class, ArrayList.class, ArrayList.class);
        featureMethod.setAccessible(true); Object input = featureMethod.invoke(null, features, ids, categories);
        Method datasetMethod = wrapper.getDeclaredMethod("dataset", input.getClass(), ArrayList.class, String.class);
        datasetMethod.setAccessible(true);
        Loaded result = new Loaded(); result.dataset = (Dataset) datasetMethod.invoke(null, input, categories, votes);
        result.ids = ids; Field missing = input.getClass().getDeclaredField("missing"); missing.setAccessible(true);
        result.missing = missing.getInt(input); return result;
    }

    static DataOutputStream binary(String path) throws Exception {
        return new DataOutputStream(new BufferedOutputStream(new FileOutputStream(path), 1024 * 1024));
    }
    static Matrix matrix(Mdistance object, String name) throws Exception {
        Field field = Mdistance.class.getDeclaredField(name); field.setAccessible(true);
        return (Matrix) field.get(object);
    }
    static void finite(double value, String context) {
        if (!Double.isFinite(value)) throw new IllegalArgumentException("Non-finite " + context);
    }

    static void prepare(String[] args) throws Exception {
        long start = System.nanoTime();
        Loaded loaded = load(args[1], args[2], args[3], args[4]);
        Dataset dataset = loaded.dataset; File state = new File(args[5]); state.mkdirs();
        int n = dataset.getExampleSize(), p = dataset.numAttributes() - 1, c = dataset.getCategorySize();
        double loadSeconds = (System.nanoTime() - start) / 1.e9; start = System.nanoTime();
        double[][] probs = new double[n][c]; int[] counts = new int[c];
        Dataset[] subsets = new Dataset[c];
        for (int k = 0; k < c; k++) subsets[k] = new Dataset(dataset, 0);
        for (int i = 0; i < n; i++) {
            Example e = dataset.getExampleByIndex(i);
            MultiNoisyLabelSet votes = e.getMultipleNoisyLabelSet(0);
            for (int k = 0; k < votes.getLabelSetSize(); k++)
                probs[i][votes.getLabel(k).getValue()] += 1.0 / votes.getLabelSetSize();
            int label = Utils.maxIndex(probs[i]); counts[label]++;
            e.setIntegratedLabel(new Label(null, String.valueOf(label), e.getId(), "G"));
            subsets[label].addExample(e);
        }
        boolean enhance = true; for (int count : counts) if (count < 10) enhance = false;
        Mdistance[] distance = new Mdistance[c];
        DataOutputStream inverse = binary(new File(state, "inverse.bin").getPath());
        try {
            for (int k = 0; k < c; k++) {
                distance[k] = new Mdistance(subsets[k]);
                Matrix a = matrix(distance[k], "ACovariances"), cov = matrix(distance[k], "Covariances");
                for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) {
                    finite(a.get(i,j), "author inverse covariance"); finite(cov.get(i,j), "author covariance");
                    inverse.writeDouble(a.get(i,j));
                }
            }
        } finally { inverse.close(); }
        double covarianceSeconds = (System.nanoTime() - start) / 1.e9; start = System.nanoTime();
        DataOutputStream x = binary(new File(state, "features.bin").getPath());
        DataOutputStream enhanced = binary(new File(state, "enhanced.bin").getPath());
        try {
            for (int i = 0; i < n; i++) {
                Example e = dataset.getExampleByIndex(i);
                for (int j = 0; j < p; j++) x.writeDouble(e.value(j));
                double min = Double.MAX_VALUE, max = Double.MIN_VALUE; double[] d = new double[c];
                for (int k = 0; k < c; k++) {
                    if (counts[k] > 0) {
                        d[k] = distance[k].calMDistance(e); finite(d[k], "author centroid distance");
                        if (d[k] > max) max = d[k]; if (d[k] < min) min = d[k];
                    }
                }
                double[] probs2 = new double[c];
                for (int k = 0; k < c; k++) {
                    if (d[k] > 0) probs2[k] = (max - d[k]) / (max - min);
                }
                if (enhance) {
                    for (int k = 0; k < c; k++) { finite(probs2[k], "author LDE probability"); probs[i][k] += probs2[k]; }
                    Utils.normalize(probs[i]);
                }
                for (int k = 0; k < c; k++) { finite(probs[i][k], "enhanced probability"); enhanced.writeDouble(probs[i][k]); }
            }
        } finally { x.close(); enhanced.close(); }
        double ldeSeconds = (System.nanoTime() - start) / 1.e9;
        PrintWriter meta = new PrintWriter(new File(state, "state.json"), "UTF-8");
        meta.println("{\"N\":"+n+",\"P\":"+p+",\"C\":"+c+",\"mv_initial_class_counts\":"+Arrays.toString(counts)+
            ",\"lde_enabled\":"+enhance+",\"search_prefix_objects\":"+(int)(n*.5/c)+
            ",\"missing_feature_cells_imputed\":"+loaded.missing+",\"load_and_imputation_seconds\":"+loadSeconds+
            ",\"mv_covariance_inverse_seconds\":"+covarianceSeconds+",\"author_lde_export_seconds\":"+ldeSeconds+
            ",\"class_excluded\":true,\"true_label_initialized\":false}"); meta.close();
    }

    static double quadratic(double[] x, double[] y, double[][] a) {
        int p = x.length; double[] delta = new double[p], product = new double[p];
        for (int i = 0; i < p; i++) delta[i] = x[i] - y[i];
        // Same summation order as Jama Matrix.times: output column, input index.
        for (int j = 0; j < p; j++) { double sum = 0; for (int i = 0; i < p; i++) sum += delta[i]*a[i][j]; product[j] = sum; }
        double sum = 0; for (int i = 0; i < p; i++) sum += product[i]*delta[i]; return sum;
    }

    static void refine(String[] args) throws Exception {
        int m = Integer.parseInt(args[3]), p = Integer.parseInt(args[4]), c = Integer.parseInt(args[5]);
        double[][] x = new double[m][p]; double[][][] a = new double[c][p][p];
        DataInputStream input = new DataInputStream(new BufferedInputStream(new FileInputStream(args[1])));
        try { for (int i=0;i<m;i++) for(int j=0;j<p;j++) x[i][j]=input.readDouble(); } finally {input.close();}
        input = new DataInputStream(new BufferedInputStream(new FileInputStream(args[2])));
        try {for(int k=0;k<c;k++) for(int i=0;i<p;i++) for(int j=0;j<p;j++) a[k][i][j]=input.readDouble();} finally {input.close();}
        BufferedReader pairs = new BufferedReader(new FileReader(args[6])); RandomAccessFile out = new RandomAccessFile(args[7], "rw");
        long count=0; String line;
        try {while((line=pairs.readLine())!=null) {
            String[] v=line.split("\\t"); int i=Integer.parseInt(v[0]),j=Integer.parseInt(v[1]); double sum=0;
            for(int k=0;k<c;k++) {double q=quadratic(x[i],x[j],a[k]); double value=q!=0?Math.sqrt(q):0; finite(value,"exact refined pair distance");sum+=value;}
            out.seek(((long)i*m+j)*8);out.writeDouble(sum);out.seek(((long)j*m+i)*8);out.writeDouble(sum);count++;
        }} finally {pairs.close();out.close();}
        System.out.println("{\"refined_pairs\":"+count+"}");
    }

    static void post(String[] args) throws Exception {
        long start=System.nanoTime(); Loaded loaded=load(args[1],args[2],args[3],args[4]); Dataset dataset=loaded.dataset;
        int n=dataset.getExampleSize(),c=dataset.getCategorySize(),cap=(int)(n*.5/c);
        File state=new File(args[5]); double[][] probs=new double[n][c];
        DataInputStream input=new DataInputStream(new BufferedInputStream(new FileInputStream(new File(state,"enhanced.bin"))));
        try {for(int i=0;i<n;i++)for(int k=0;k<c;k++)probs[i][k]=input.readDouble();} finally{input.close();}
        int[] map=new int[n];int m=0;BufferedReader mappings=new BufferedReader(new FileReader(args[7]));String line;int cursor=0;
        try{while((line=mappings.readLine())!=null){map[cursor]=Integer.parseInt(line);m=Math.max(m,map[cursor]+1);cursor++;}}finally{mappings.close();}
        if(cursor!=n)throw new IllegalArgumentException("Unique distance map size mismatch");
        HashMap<String,Integer>[] workerLabels=new HashMap[n];
        for(int i=0;i<n;i++){workerLabels[i]=new HashMap<String,Integer>();MultiNoisyLabelSet votes=dataset.getExampleByIndex(i).getMultipleNoisyLabelSet(0);for(int k=0;k<votes.getLabelSetSize();k++){Label v=votes.getLabel(k);workerLabels[i].put(v.getWorkerId(),v.getValue());}}
        RandomAccessFile distanceFile=new RandomAccessFile(args[6],"r");int[] prediction=new int[n];
        byte[] bytes=new byte[m*8];double[] distances=new double[n];double sortSeconds=0;long kernelStart=System.nanoTime();
        try {for(int i=0;i<n;i++) {
            distanceFile.seek((long)map[i]*m*8);distanceFile.readFully(bytes);ByteBuffer buffer=ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN);double[] unique=new double[m];for(int j=0;j<m;j++)unique[j]=buffer.getDouble();
            for(int j=0;j<n;j++){distances[j]=unique[map[j]];finite(distances[j],"ranking distance");}
            long sortStart=System.nanoTime();int[] index=Utils.sort(distances);sortSeconds+=(System.nanoTime()-sortStart)/1.e9;
            double[] counts=new double[c];double[][] maxPro=new double[cap][c];double[] filtered=new double[cap];Kalman kalman=new Kalman(.1,1,1,0);
            MultiNoisyLabelSet votes=dataset.getExampleByIndex(i).getMultipleNoisyLabelSet(0);
            for(int j=0;j<cap;j++) {
                double same=0,shared=0;
                for(int k=0;k<votes.getLabelSetSize();k++) {
                    Label target = votes.getLabel(k);
                    Integer value = workerLabels[index[j]].get(target.getWorkerId());
                    if(value!=null){shared++;if(value==target.getValue())same+=1.0;}
                }
                double weight=shared==0?0:same/shared;double[] row=new double[c];
                for(int k=0;k<c;k++){counts[k]+=weight*probs[index[j]][k];row[k]=counts[k];}
                if(Utils.sum(row)!=0)Utils.normalize(row);
                int[] classSort=Utils.sort(row);double margin=row[classSort[c-1]]-row[classSort[c-2]];double smoothed=j==0?margin:kalman.update(margin,0);
                finite(smoothed,"filtered prefix margin");
                maxPro[j] = row;
                filtered[j] = smoothed;
            }
            prediction[i] = Utils.maxIndex(maxPro[Utils.maxIndex(filtered)]);
        }} finally {distanceFile.close();}
        double kernelSeconds=(System.nanoTime()-kernelStart)/1.e9;
        HashMap<String,Integer> indices=new HashMap<String,Integer>();for(int i=0;i<n;i++)indices.put(dataset.getExampleByIndex(i).getId(),i);
        PrintWriter out=new PrintWriter(args[8],"UTF-8");out.println("object,pred");for(String id:loaded.ids)out.println(id+","+prediction[indices.get(id)]);out.close();
        out=new PrintWriter(args[8]+".timing.json","UTF-8");out.println("{\"post_including_load_seconds\":"+(System.nanoTime()-start)/1.e9+",\"post_kernel_seconds\":"+kernelSeconds+",\"full_weka_sort_seconds\":"+sortSeconds+",\"indexed_worker_lookup\":true,\"causal_tail_pruned\":true,\"search_prefix_objects\":"+cap+"}");out.close();
    }

    public static void main(String[] args) throws Exception {
        if(args[0].equals("prepare"))prepare(args);
        else if(args[0].equals("refine"))refine(args);
        else if(args[0].equals("post"))post(args);
        else throw new IllegalArgumentException("Unknown bridge operation");
    }
}
