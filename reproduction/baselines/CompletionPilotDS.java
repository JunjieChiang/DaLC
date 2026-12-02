// Input adapter for the existing CEKA DawidSkene implementation. No gold/features.
import java.io.*;
import java.util.*;
import ceka.consensus.ds.DawidSkene;
import ceka.core.*;
import weka.core.Attribute;
import weka.core.FastVector;

public class CompletionPilotDS {
    public static void main(String[] args) throws Exception {
        if (args.length != 4) throw new IllegalArgumentException("answer.csv predictions.csv classNum seed");
        int classNum = Integer.parseInt(args[2]);
        System.setProperty("dalc.pilot.dsTieSeed", args[3]);
        FastVector categories = new FastVector();
        for (int c = 0; c < classNum; c++) categories.addElement(Integer.toString(c));
        FastVector attributes = new FastVector();
        attributes.addElement(new Attribute("class", categories));
        Dataset dataset = new Dataset("completion-pilot", attributes, 0);
        dataset.setClassIndex(0);
        for (int c = 0; c < classNum; c++) dataset.addCategory(new Category(null, Integer.toString(c)));
        Map<String, Example> objects = new LinkedHashMap<String, Example>();
        Map<String, Worker> workers = new LinkedHashMap<String, Worker>();
        Set<String> pairs = new HashSet<String>();
        BufferedReader reader = new BufferedReader(new FileReader(args[0]));
        String line = reader.readLine();
        if (!"object,worker,label".equals(line)) throw new IllegalArgumentException("Unexpected header");
        while ((line = reader.readLine()) != null) {
            String[] row = line.split(",", -1);
            if (row.length != 3) throw new IllegalArgumentException("Invalid annotation");
            String obj = row[0], wid = row[1];
            int label = Integer.parseInt(row[2]);
            if (label < 0 || label >= classNum || !pairs.add(obj + ":" + wid))
                throw new IllegalArgumentException("Invalid class or duplicate pair");
            if (!objects.containsKey(obj)) {
                dataset.addExample(new Example(1, obj));
                objects.put(obj, dataset.getExampleById(obj));
            }
            if (!workers.containsKey(wid)) {
                Worker w = new Worker(wid); dataset.addWorker(w); workers.put(wid, w);
            }
            Label vote = new Label(null, row[2], obj, wid);
            objects.get(obj).addNoisyLabel(vote); workers.get(wid).addNoisyLabel(vote);
        }
        reader.close();
        new DawidSkene(20).doInference(dataset);
        PrintWriter writer = new PrintWriter(new OutputStreamWriter(new FileOutputStream(args[1]), "UTF-8"));
        writer.println("object,pred");
        for (Example obj : objects.values()) writer.println(obj.getId() + "," + obj.getIntegratedLabel().getValue());
        writer.close();
    }
}
